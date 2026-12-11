"""Native-detail registration recovery keeps the original quality gates."""
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.identity import FaceIdentity, IdentityError, OwnerProfile


FACE = np.array([100, 70, 140, 180, 140, 120, 200, 120, 170, 155,
                 145, 205, 195, 205, .89], np.float32)


def setup(tmp_path):
    engine = FaceIdentity(OwnerProfile(tmp_path / "owner"))
    engine._detector, engine._recognizer = Mock(), Mock()
    engine._recognizer.alignCrop.return_value = np.zeros((112, 112, 3), np.uint8)
    engine._recognizer.feature.return_value = np.ones((1, 128), np.float32)
    frame = np.random.default_rng(18).integers(60, 190, (720, 1280, 3), np.uint8)
    refined = FACE.copy()
    refined[:14] *= 2
    refined[[0, 4, 6, 8, 10, 12]] -= 4  # Crop origin x=4, y=0.
    refined[:14] *= 640/680
    refined[-1] = .99
    return engine, frame, refined


def test_registration_recovers_reduced_frame_landmarks_without_lowering_confidence(tmp_path):
    engine, frame, refined = setup(tmp_path)
    engine._detector.detect.side_effect = [(1, np.array([FACE])), (1, np.array([refined]))]
    sample, score = engine.enrollment_candidate(frame)
    assert sample.shape == (128,) and np.linalg.norm(sample) == pytest.approx(1.)
    assert score > 0 and engine._last_face_count == 1
    assert engine._detector.detect.call_count == 2
    engine._recognizer.feature.assert_called_once()
    # Both detector inputs and SFace source retain original BGR channels.
    aligned_source = engine._recognizer.alignCrop.call_args.args[0]
    np.testing.assert_array_equal(aligned_source, frame[0:680, 4:676])
    assert not engine.profile.exists


def test_failed_retry_never_accepts_bad_registration_or_recurses(tmp_path):
    engine, frame, refined = setup(tmp_path)
    refined[-1] = .89
    engine._detector.detect.side_effect = [(1, np.array([FACE])), (1, np.array([refined]))]
    with pytest.raises(IdentityError, match="недостаточно"):
        engine.enrollment_candidate(frame)
    assert engine._detector.detect.call_count == 2
    engine._recognizer.feature.assert_not_called()
    assert engine._last_face_count == 1 and not engine.profile.exists


def test_global_multiple_faces_cannot_be_hidden_by_a_local_crop(tmp_path):
    engine, frame, _ = setup(tmp_path)
    engine._detector.detect.return_value = (2, np.array([FACE, FACE]))
    with pytest.raises(IdentityError, match="одно лицо"):
        engine.enrollment_candidate(frame)
    engine._detector.detect.assert_called_once()
    engine._recognizer.feature.assert_not_called()


def test_real_blur_is_not_fixed_by_retrying_a_crop(tmp_path):
    engine, frame, refined = setup(tmp_path)
    first = FACE.copy()
    first[-1] = .99
    engine._detector.detect.side_effect = [(1, np.array([first])), (1, np.array([refined]))]
    with pytest.raises(IdentityError, match="размыто"):
        engine.enrollment_candidate(np.full_like(frame, 128))
    engine._recognizer.feature.assert_not_called()
    assert engine._detector.detect.call_count == 2
