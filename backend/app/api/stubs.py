"""Planned endpoints from the project brief. They exist so /docs shows the full contract, and all answer 501 until built."""
from fastapi import APIRouter
from app.core.errors import not_implemented

router = APIRouter(tags=["planned (not implemented)"])
PLANNED = [
    ("POST", "/api/audio/start"), ("POST", "/api/audio/stop"), ("GET", "/api/audio/status/{id}"),
    ("GET", "/api/transcripts"), ("GET", "/api/alerts"), ("GET", "/api/speakers"),
    ("POST", "/api/sign/video"), ("POST", "/api/sign/translate"), ("POST", "/api/sound/detect"),
    ("POST", "/api/tts/speak"), ("GET", "/api/settings"), ("PUT", "/api/settings"),
]
def _make(method, path):
    async def handler():
        raise not_implemented(f"{method} {path}")
    return handler
for method, path in PLANNED:
    router.add_api_route(path, _make(method, path), methods=[method], status_code=501, summary=f"{method} {path} (planned)")
