from typing import Any
from pydantic import BaseModel


class SynthesizeRequest(BaseModel):
    model: str
    text: str
    speaker: str | None = None
    language: str | None = None
    output_format: str = "wav"
    options: dict[str, Any] = {}


