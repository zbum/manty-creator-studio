"""On-device face detection (Apple Vision via a small compiled Swift helper; no network)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

DETECTOR_SRC = Path(__file__).resolve().parents[2] / "scripts" / "detect_faces.swift"
DETECTOR_BIN = Path.home() / ".cache/mantyblur/bin/detect_faces"


def face_detector() -> Path:
    """Compile the detector once (and again whenever its source changes)."""
    if not DETECTOR_BIN.exists() or DETECTOR_BIN.stat().st_mtime < DETECTOR_SRC.stat().st_mtime:
        DETECTOR_BIN.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", str(DETECTOR_SRC), "-o", str(DETECTOR_BIN)], check=True,
                       capture_output=True)
    return DETECTOR_BIN


def detect_faces(paths: list[Path]) -> list[list[tuple[float, float, float, float, float]]]:
    """Per image: ``(x0, y0, x1, y1, confidence)`` in that image's pixels, top-left origin."""
    if not paths:
        return []
    out = subprocess.run([str(face_detector()), *map(str, paths)], capture_output=True, text=True,
                         check=True).stdout
    return [[tuple(f) for f in json.loads(line)["faces"]] for line in out.splitlines()]
