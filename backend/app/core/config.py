import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

@dataclass(frozen=True)
class Settings:
    """Configuration comes from environment variables. No secrets live in code."""
    version: str = "0.1.0"
    allowed_origins: tuple = ("http://localhost:5173",)
    isl_dir: Path = BACKEND_DIR / "isl"
    whisper_model_dir: Path = BACKEND_DIR / "app" / "audio" / "models" / "whisper"
    resend_api_key: str = ""
    emergency_email_from: str = ""

def get_settings() -> Settings:
    origins = os.environ.get("ALM_ALLOWED_ORIGINS")
    isl = os.environ.get("ALM_ISL_DIR")
    whisper = os.environ.get("ALM_WHISPER_MODEL_DIR")
    return Settings(
        allowed_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else Settings.allowed_origins,
        isl_dir=(BACKEND_DIR / isl).resolve() if isl else Settings.isl_dir,
        whisper_model_dir=Path(whisper).expanduser().resolve() if whisper else Settings.whisper_model_dir,
        resend_api_key=os.environ.get("RESEND_API_KEY", "").strip(),
        emergency_email_from=os.environ.get("ALM_EMERGENCY_EMAIL_FROM", "").strip(),
    )
