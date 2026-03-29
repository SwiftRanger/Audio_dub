from pydantic import BaseModel
from typing import List

class TranscribeRequest(BaseModel):
    filepath: str

class TranslateRequest(BaseModel):
    segments: list
    source_lang: str = "auto"
    target_lang: str = "te"

class SegmentDub(BaseModel):
    id: int
    text: str
    voice: str
    pitch_shift: str = "+0Hz" # Allows dynamic voice modulation
    tag: str = "Unknown"      # Carries the Pyannote speaker label

class DubRequest(BaseModel):
    segments: List[SegmentDub]