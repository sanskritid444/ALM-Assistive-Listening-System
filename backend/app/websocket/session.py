"""/ws/session: one long-lived connection per browser tab. Events flow server -> client (see docs/WEBSOCKET.md)."""
import json, uuid
from datetime import datetime, timezone
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.core.config import get_settings

router = APIRouter()

def _error(code: str, message: str) -> dict:
    return {"type": "error", "code": code, "message": message}

@router.websocket("/ws/session")
async def session(ws: WebSocket):
    origin = ws.headers.get("origin")  # browsers always send it; non-browser tools may not
    if origin and origin not in get_settings().allowed_origins:
        await ws.close(code=1008); return
    await ws.accept()
    isl = ws.app.state.isl
    await ws.send_json({"type": "ready", "session_id": str(uuid.uuid4()), "server_time": datetime.now(timezone.utc).isoformat(),
                        "capabilities": {"sign_predict": isl.can_predict, "text_to_sign": isl.can_map_text, "audio": False, "sound": False, "tts": False}})
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json(_error("bad_json", "Messages must be JSON.")); continue
            kind = msg.get("type") if isinstance(msg, dict) else None
            if kind == "ping": await ws.send_json({"type": "pong", "server_time": datetime.now(timezone.utc).isoformat()})
            elif kind == "hello": await ws.send_json({"type": "hello_ack"})
            else: await ws.send_json(_error("unknown_type", f"Unsupported message type: {kind!r}"))  # audio/video messages come later
    except WebSocketDisconnect:
        pass  # client closed the tab or stopped the session
