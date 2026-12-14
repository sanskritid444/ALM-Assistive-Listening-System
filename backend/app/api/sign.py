import base64
from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool
from app.core.errors import ApiError
from app.schemas.events import SignPredictRequest, SignEvent, ReverseRequest, ReverseResponse

router = APIRouter(prefix="/api/sign", tags=["sign"])

def _decode(frames_b64: list[str]):
    """Base64 JPEG -> list of OpenCV BGR arrays, which is what Member 2's predict_frames expects."""
    import cv2, numpy as np
    out = []
    for i, f in enumerate(frames_b64):
        try:
            img = cv2.imdecode(np.frombuffer(base64.b64decode(f, validate=True), np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is None: raise ApiError(422, "bad_frame", f"Frame {i} is not a valid base64 JPEG image.")
        out.append(img)
    return out

@router.post("/predict", response_model=SignEvent)
async def predict(body: SignPredictRequest, request: Request):
    """Recognise one isolated sign from a short window of camera frames."""
    isl = request.app.state.isl
    if not isl.can_predict:
        raise ApiError(503, "model_unavailable", isl.reasons.get("sign_predict") or isl.reasons.get("isl") or "Sign model is not loaded.")
    frames = await run_in_threadpool(_decode, body.frames)
    r = await run_in_threadpool(isl.predict, frames, body.timestamp)
    return SignEvent(label=r["label"], confidence=r["confidence"], timestamp=body.timestamp, uncertain=r["label"] == "uncertain", model=r.get("model", "isl_classifier"))

@router.post("/reverse", response_model=ReverseResponse)
async def reverse(body: ReverseRequest, request: Request):
    """Text -> which words have a sign clip. `emergency_suggested` only SUGGESTS an action; the UI must ask the user."""
    isl = request.app.state.isl
    if not isl.can_map_text:
        raise ApiError(503, "mapping_unavailable", isl.reasons.get("isl") or "Text-to-sign mapping is not loaded.")
    return await run_in_threadpool(isl.map_text, body.text)
