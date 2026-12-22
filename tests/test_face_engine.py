"""Tests for the detection passes of the face engine."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from src.services.model_manager import _FaceEngine

IMAGE = np.zeros((100, 100, 3), dtype=np.uint8)
NO_FACE = (np.empty((0, 5), dtype=np.float32), np.empty((0, 5, 2), dtype=np.float32))
ONE_FACE = (
    np.array([[10, 10, 90, 90, 0.9]], dtype=np.float32),
    np.zeros((1, 5, 2), dtype=np.float32),
)


def make_engine(detections: list, fallback_size: int = 320) -> _FaceEngine:
    """Build an engine whose detector returns the given results in order."""
    det = MagicMock()
    det.detect.side_effect = detections
    rec = MagicMock()
    rec.get_feat.return_value = np.ones((1, 512), dtype=np.float32)
    return _FaceEngine(
        det=det,
        rec=rec,
        face_cls=MagicMock(),
        face_align=MagicMock(),
        det_size=640,
        fallback_size=fallback_size,
    )


def test_retries_at_the_smaller_size_when_no_face_is_found() -> None:
    """A close-up face missed by the first pass is found by the second."""
    engine = make_engine([NO_FACE, ONE_FACE])

    assert len(engine.get(IMAGE)) == 1
    assert engine.det.detect.call_count == 2
    assert engine.det.detect.call_args.kwargs["input_size"] == (320, 320)


def test_does_not_retry_when_a_face_is_found() -> None:
    """The common case pays for one pass only."""
    engine = make_engine([ONE_FACE])

    assert len(engine.get(IMAGE)) == 1
    assert engine.det.detect.call_count == 1


def test_returns_nothing_when_both_passes_find_nothing() -> None:
    """An image without faces still returns an empty list."""
    engine = make_engine([NO_FACE, NO_FACE])

    assert engine.get(IMAGE) == []
    engine.rec.get_feat.assert_not_called()


def test_fallback_can_be_disabled() -> None:
    """Size 0 turns the second pass off."""
    engine = make_engine([NO_FACE], fallback_size=0)

    assert engine.get(IMAGE) == []
    assert engine.det.detect.call_count == 1


def test_fallback_not_smaller_than_the_first_pass_is_ignored() -> None:
    """Repeating the same or a larger size would only cost time."""
    engine = make_engine([NO_FACE], fallback_size=640)

    assert engine.get(IMAGE) == []
    assert engine.det.detect.call_count == 1
