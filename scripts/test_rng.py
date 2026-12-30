#!/usr/bin/env python3
"""
Diagnostic: make 3 separate non-chunked Veena calls with the same speaker
to check if voice character is consistent across independent requests.
"""
import httpx, wave, io
from pathlib import Path

OUT = Path("test_output")
OUT.mkdir(exist_ok=True)

sentences = [
    ("India is tracking a dynamic start across financial markets today.", "rng1.wav"),
    ("Union Finance Minister Nirmala Sitharaman has addressed concerns about LPG supply, calling it a critical issue.", "rng2.wav"),
    ("The Sensex and Nifty are both showing positive momentum, driven by gains in steel and energy stocks.", "rng3.wav"),
]

c = httpx.Client(base_url="http://localhost:8880", timeout=300)

for text, filename in sentences:
    r = c.post("/synthesize", json={"model": "veena", "speaker": "agastya", "text": text})
    if r.status_code == 200:
        path = OUT / filename
        path.write_bytes(r.content)
        with wave.open(io.BytesIO(r.content)) as wf:
            dur = wf.getnframes() / wf.getframerate()
        print(f"  {filename}: {dur:.1f}s")
    else:
        print(f"  ERROR {filename}: {r.status_code} {r.text}")
