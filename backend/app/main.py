import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.core.errors import ApiError, api_error_handler
from app.vision.isl_adapter import IslAdapter
from app.audio.whisper_adapter import WhisperAdapter
from app.api import audio, audio_analysis, emergency, health, sign, sound, stubs
from app.websocket import session

log = logging.getLogger("alm")

@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.isl = IslAdapter(s.isl_dir)
    app.state.isl.load()  # built ONCE at startup, never per request
    for v in app.state.isl.reasons.values(): log.warning("ISL not ready: %s", v)
    app.state.whisper = WhisperAdapter(s.whisper_model_dir)
    app.state.whisper.load()  # model is built ONCE at startup, never per request
    yield

app = FastAPI(title="ALM backend", version=get_settings().version, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(get_settings().allowed_origins), allow_methods=["*"], allow_headers=["*"])
app.add_exception_handler(ApiError, api_error_handler)
for r in (health.router, sign.router, audio.router, audio_analysis.router, sound.router, emergency.router, stubs.router, session.router): app.include_router(r)
