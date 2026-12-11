"""Enrollment/recognition share BGR alignment, quality scale and safe storage."""
from pathlib import Path
from unittest.mock import Mock
import ast

import numpy as np
import pytest

from workplace_guard.identity import FaceIdentity, OwnerProfile


def identity_with_face(tmp_path):
    engine = FaceIdentity(OwnerProfile(tmp_path / "owner"))
    engine._detector, engine._recognizer = Mock(), Mock()
    # YuNet sees a frame downscaled from 1280 to 640 pixels.
    face = np.array([100, 70, 140, 180, 140, 120, 200, 120, 170, 155,
                     145, 205, 195, 205, .99], dtype=np.float32)
    engine._detector.detect.return_value = (1, np.array([face]))
    engine._recognizer.alignCrop.return_value = np.zeros((112, 112, 3), np.uint8)
    engine._recognizer.feature.return_value = np.arange(1, 129, dtype=np.float32)[None, :]
    frame = np.random.default_rng(101).integers(60, 190, (720, 1280, 3), dtype=np.uint8)
    return engine, frame, face


def test_enrollment_and_monitor_restore_same_original_bgr_landmarks(tmp_path):
    engine, frame, detected = identity_with_face(tmp_path)
    monitor = engine.inspect(frame)[0]
    enrollment = engine.inspect(frame, enrollment=True)[0]
    np.testing.assert_array_equal(monitor.embedding, enrollment.embedding)
    assert monitor.quality_metrics["normalized_sharpness"] == enrollment.quality_metrics["normalized_sharpness"]
    assert monitor.quality_metrics["alignment"] == enrollment.quality_metrics["alignment"] == "ok"
    for call in engine._recognizer.alignCrop.call_args_list:
        assert call.args[0] is frame  # No RGB conversion or differently resized alignment input.
        expected = detected.copy()
        expected[:14] *= 2
        np.testing.assert_array_equal(call.args[1], expected)
    assert len(engine.timings.samples["alignment"]) == 2
    assert len(engine.timings.samples["sface"]) == 2


@pytest.mark.parametrize("aligned", [None, np.zeros((100, 100, 3), np.uint8),
                                    np.zeros((112, 112, 3), np.float32)])
def test_invalid_alignment_is_uncertainty_not_negative_identity(tmp_path, aligned):
    engine, frame, _ = identity_with_face(tmp_path)
    engine._recognizer.alignCrop.return_value = aligned
    face = engine.inspect(frame)[0]
    assert face.embedding is None and not face.negative_evidence_allowed
    assert face.quality_outcome == "LOW_QUALITY"
    assert face.quality_metrics["alignment"] == "failed"
    engine._recognizer.feature.assert_not_called()


def test_adding_new_quality_samples_does_not_certify_legacy_profile(tmp_path):
    basis = np.eye(128, dtype=np.float32)
    samples = [basis[0] + .3*basis[i] for i in (1, 2, 3)]
    profile = OwnerProfile(tmp_path / "профиль владельца")
    profile.enroll(samples)
    previous_threshold = profile.metadata()["threshold"]
    profile.add_samples([basis[0]+.4*basis[4]], quality_policy_version=2)
    assert profile.metadata()["audit"]["legacy_quality_unknown"]
    assert profile.metadata()["threshold"] >= previous_threshold
    # Explicit replacement records that all new views passed the common gate.
    profile.enroll(samples, quality_policy_version=2)
    assert not profile.metadata()["audit"]["legacy_quality_unknown"]
    assert profile.load().shape == (3, 128)


def test_os_lock_is_isolated_in_platform_adapter_and_keyboard_hooks_are_forbidden():
    # Active protection is explicitly optional. Identity/camera/monitoring must
    # never call native locking directly; the consent/policy tests additionally
    # exercise runtime gating with a mock, never locking the developer machine.
    root = Path(__file__).resolve().parents[1] / "workplace_guard"
    forbidden = {"BlockInput", "SetWindowsHookExA", "SetWindowsHookExW"}
    for source in root.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden, source
                if node.attr == "LockWorkStation":
                    assert source == root / "platforms" / "windows.py"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden, source
                assert node.id != "LockWorkStation", source
