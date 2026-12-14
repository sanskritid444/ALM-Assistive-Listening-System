"""Opt-in emergency location email delivery through Resend."""
import html
import json
import re
import threading
import time
import urllib.error
import urllib.request

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.errors import ApiError

router = APIRouter(prefix="/api/emergency", tags=["emergency"])
_send_lock = threading.Lock()
_last_sent_by_recipient = {}
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class LocationAlert(BaseModel):
    recipient_email: str = Field(max_length=254)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    sound_label: str = Field(min_length=1, max_length=100)
    confidence: float = Field(ge=0, le=1)
    event_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,100}$")


@router.post("/email-location")
def email_location(alert: LocationAlert):
    """Send an emergency email after the frontend has user opt-in and a location fix."""
    settings = get_settings()
    if not settings.resend_api_key or not settings.emergency_email_from:
        raise ApiError(503, "email_not_configured", "Emergency email is not configured. Set RESEND_API_KEY and ALM_EMERGENCY_EMAIL_FROM in backend/.env.")
    recipient = alert.recipient_email.strip()
    if not _EMAIL_RE.fullmatch(recipient):
        raise ApiError(422, "invalid_email", "Enter a valid emergency contact email address.")

    now = time.monotonic()
    with _send_lock:
        last = _last_sent_by_recipient.get(recipient.lower(), 0)
        if now - last < 60:
            raise ApiError(429, "email_cooldown", "An emergency email was sent recently. Please wait before sending another.")
        _last_sent_by_recipient[recipient.lower()] = now

    lat, lon = alert.latitude, alert.longitude
    map_url = f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"
    safe_label = html.escape(alert.sound_label)
    payload = {
        "from": settings.emergency_email_from,
        "to": [recipient],
        "subject": f"ALM emergency check: {alert.sound_label[:70]}",
        "text": (f"ALM detected a possible critical sound: {alert.sound_label}.\n"
                 f"The alert was not acknowledged within 30 seconds. Uncalibrated YAMNet model score: {alert.confidence:.0%}.\n"
                 f"Last location: {lat:.6f}, {lon:.6f}\nMap: {map_url}\n"
                 "This is an automated, model-generated alert. Please try to contact the person and verify the situation."),
        "html": (f"<p>ALM detected a possible critical sound: <strong>{safe_label}</strong>.</p>"
                 f"<p>The alert was not acknowledged within 30 seconds. Uncalibrated YAMNet model score: {alert.confidence:.0%}.</p>"
                 f"<p>Last location: <a href=\"{html.escape(map_url, quote=True)}\">{lat:.6f}, {lon:.6f}</a></p>"
                 "<p>This is an automated, model-generated alert. Please try to contact the person and verify the situation.</p>"),
    }
    request = urllib.request.Request(
        "https://api.resend.com/emails", data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {settings.resend_api_key}",
                 "Content-Type": "application/json", "Idempotency-Key": alert.event_id},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        with _send_lock:
            _last_sent_by_recipient.pop(recipient.lower(), None)
        raise ApiError(502, "email_delivery_failed", "The email provider rejected the emergency alert. Check its API key, sender verification, and recipient settings.") from exc
    except Exception as exc:
        with _send_lock:
            _last_sent_by_recipient.pop(recipient.lower(), None)
        raise ApiError(502, "email_delivery_failed", "Could not reach the email provider. The emergency email was not confirmed as sent.") from exc
    return {"status": "sent", "provider": "resend", "email_id": result.get("id")}
