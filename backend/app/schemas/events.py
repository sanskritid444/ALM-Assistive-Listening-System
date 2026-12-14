"""Request/response and WebSocket event shapes. These match what the frontend's mock services already emit."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

class SignEvent(BaseModel):
    type: Literal["sign"] = "sign"
    model: str = "isl_classifier"
    label: str
    confidence: float = Field(ge=0, le=1)
    timestamp: float = 0.0
    uncertain: bool = False  # True when label == "uncertain" (below the model's 60% threshold)

class TranscriptEvent(BaseModel):
    type: Literal["transcript"] = "transcript"
    id: str; time: str; speaker: str; text: str
    confidence: float = Field(ge=0, le=1)

class SoundEvent(BaseModel):
    type: Literal["sound"] = "sound"
    id: str; time: str; category: str
    severity: Literal["info", "warning", "critical"]
    confidence: float = Field(ge=0, le=1)

class SignPredictRequest(BaseModel):
    frames: list[str] = Field(min_length=1, max_length=120, description="Base64 JPEG frames, oldest first, NOT mirrored")
    timestamp: float = 0.0

class ReverseRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

class SignMapping(BaseModel):
    word: str
    sign_available: bool
    asset: Optional[str] = None      # clip filename, e.g. "doctor.mp4"
    fallback: Optional[str] = None   # "fingerspell" when there is no clip

class ReverseResponse(BaseModel):
    mapping: list[SignMapping]
    emergency_suggested: bool = False  # a SUGGESTION for the UI to offer, never an automatic action
    matched_emergency_word: Optional[str] = None
