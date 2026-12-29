from pathlib import Path

from mantyblur_engine import faces


def test_packaged_app_uses_prebuilt_detector(monkeypatch, tmp_path):
    prebuilt = tmp_path / "detect_faces"
    monkeypatch.setenv("MANTYBLUR_FACE_DETECTOR", str(prebuilt))
    # Must not try to compile (the source tree does not exist inside the app bundle).
    monkeypatch.setattr(faces, "DETECTOR_SRC", Path("/nonexistent/detect_faces.swift"))
    assert faces.face_detector() == prebuilt
