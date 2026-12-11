"""Профиль и temporal identity проверяются без камеры и загрузки моделей."""

from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import (
    DEFAULT_FACE_MODEL, FaceIdentity, FaceSample, IdentityError, OwnerProfile,
)
from workplace_guard.tracking import TrackedDetection


def feature(axis=0):
    value = np.zeros(128, dtype=np.float32)
    value[axis] = 1
    return value


def samples():
    return [feature() + feature(index) * 0.1 for index in (1, 2, 3)]


def track(track_id=1, box=(0, 0, 100, 140), state="confirmed", visible=True):
    return TrackedDetection(track_id, Detection(box, 0.8), state, "temporal", visible)


@pytest.fixture
def frame():
    return np.random.default_rng(3).integers(0, 255, (240, 320, 3), dtype=np.uint8)


@pytest.fixture
def profile(tmp_path):
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll(samples())
    return profile


@pytest.fixture
def engine(profile, monkeypatch):
    clock = Mock(return_value=10.0)
    identity = FaceIdentity(profile, clock=clock, interval_frames=1)
    monkeypatch.setattr(identity, "inspect", Mock(return_value=[FaceSample((20, 10, 40, 40), feature())]))
    return identity


def test_profile_roundtrip_normalizes_templates(profile):
    assert profile.exists
    templates = profile.load()
    assert templates.shape == (3, 128)
    np.testing.assert_allclose(np.linalg.norm(templates, axis=1), 1, atol=1e-6)
    assert [item.name for item in profile.directory.iterdir()] == ["profile.npz"]


def test_profile_missing_is_none(tmp_path):
    owner = OwnerProfile(tmp_path / "absent")
    assert not owner.exists
    assert owner.load() is None
    assert owner.signature() is None


@pytest.mark.parametrize("values", [[], samples()[:2], samples() * 7])
def test_enrollment_requires_three_to_twenty_samples(tmp_path, values):
    with pytest.raises(IdentityError, match="от 3 до 20"):
        OwnerProfile(tmp_path).enroll(values)


def test_enrollment_rejects_repeated_capture(tmp_path):
    with pytest.raises(IdentityError, match="почти одинаковые"):
        OwnerProfile(tmp_path).enroll([feature(), feature().copy(), samples()[0]])


def test_enrollment_rejects_mixed_identities(tmp_path):
    with pytest.raises(IdentityError, match="слишком различаются"):
        OwnerProfile(tmp_path).enroll([feature(), feature(1), feature(2)])


@pytest.mark.parametrize("invalid", [np.zeros(128), np.ones(12), np.full(128, np.nan), np.full(128, np.inf)])
def test_enrollment_rejects_invalid_vectors(tmp_path, invalid):
    with pytest.raises(IdentityError, match="Некорректные"):
        OwnerProfile(tmp_path).enroll([invalid, *samples()[:2]])


def test_failed_atomic_replace_preserves_previous_profile(profile, monkeypatch):
    previous = profile.path.read_bytes()
    monkeypatch.setattr("workplace_guard.owner_profile.os.replace", Mock(side_effect=PermissionError("busy")))
    with pytest.raises(IdentityError, match="сохранить"):
        profile.enroll(samples())
    assert profile.path.read_bytes() == previous
    assert list(profile.directory.glob("*.tmp")) == []


def test_profile_corruption_actionable(profile):
    profile.path.write_bytes(b"not a profile")
    with pytest.raises(IdentityError, match="повреждён"):
        profile.load()


def test_profile_object_arrays_rejected(profile):
    np.savez(profile.path, version=np.array([1]), templates=np.array([[object()]], dtype=object))
    with pytest.raises(IdentityError):
        profile.load()


def test_profile_delete_removes_only_biometrics(profile):
    neighbor = profile.directory / "notes.txt"
    neighbor.write_text("keep", encoding="utf-8")
    temporary = profile.directory / ".profile-abcd.tmp"
    temporary.write_bytes(b"interrupted enrollment")
    profile.delete()
    profile.delete()
    assert not profile.exists
    assert not temporary.exists()
    assert neighbor.read_text(encoding="utf-8") == "keep"


def test_profile_delete_failure_is_actionable(profile, monkeypatch):
    monkeypatch.setattr(Path, "unlink", Mock(side_effect=PermissionError("readonly")))
    with pytest.raises(IdentityError, match="удалить"):
        profile.delete()


def test_owner_requires_consecutive_fresh_samples(engine, frame):
    statuses = [engine.update(frame, [track()])[0].status for _ in range(3)]
    assert statuses == ["unknown", "unknown", "owner"]
    assert engine.inspect.call_count == 3


def test_cached_frames_never_increment_confirmation(engine, frame):
    engine.interval_frames = 5
    statuses = [engine.update(frame, [track()])[0].status for _ in range(11)]
    assert statuses[:10] == ["unknown"] * 10
    assert statuses[10] == "owner"
    assert engine.inspect.call_count == 3


def test_stranger_requires_observed_different_face(engine, frame):
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature(100))]
    assert [engine.update(frame, [track()])[0].status for _ in range(3)] == ["unknown", "unknown", "stranger"]


def test_missing_face_never_becomes_stranger(engine, frame):
    engine.inspect.return_value = []
    for _ in range(10):
        result = engine.update(frame, [track()])[0]
        assert result.status == "unknown"
        assert "face not found" in result.reason


def test_no_profile_does_not_load_models_or_inspect(frame, tmp_path, monkeypatch):
    engine = FaceIdentity(OwnerProfile(tmp_path))
    inspect = Mock(side_effect=AssertionError("Unnecessary inference"))
    monkeypatch.setattr(engine, "inspect", inspect)
    assert engine.update(frame, [track()])[0].status == "unknown"
    inspect.assert_not_called()


def test_uncertainty_zone_counts_as_missing_vote_without_erasing_window(engine, frame):
    engine.debug_enabled = True
    engine.update(frame, [track()])
    gray = feature() * 0.41 + feature(100) * np.sqrt(1 - 0.41**2)
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), gray)]
    result = engine.update(frame, [track()])[0]
    assert result.status == "unknown"
    assert result.debug["outcome"] == "uncertain_match"
    assert result.debug["owner_matches"] == 1
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature())]
    assert [engine.update(frame, [track()])[0].status for _ in range(3)] == ["unknown", "owner", "owner"]


def test_single_contradiction_briefly_holds_confirmed_owner_without_stranger_alert(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature(100))]
    result = engine.update(frame, [track()])[0]
    assert result.status == "owner"
    assert "awaiting confirmation" in result.reason
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature())]
    assert engine.update(frame, [track()])[0].status == "owner"


def test_missing_observation_invalidates_owner_immediately(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    assert engine.update(frame, [track(visible=False)])[0].status == "unknown"
    assert engine.update(frame, [track()])[0].status == "unknown"


def test_expired_cache_needs_fresh_confirmation(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.interval_frames = 20
    engine.clock.return_value = 12.0
    assert engine.update(frame, [track()])[0].status == "unknown"


def test_large_bbox_shift_invalidates_identity(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.interval_frames = 20
    assert engine.update(frame, [track(box=(150, 0, 100, 140))])[0].status == "unknown"


def test_overlapping_boxes_do_not_share_owner_face(engine, frame):
    tracks = [track(), track(2, box=(10, 0, 100, 140))]
    for _ in range(5):
        results = engine.update(frame, tracks)
        assert all(item.status == "unknown" for item in results)
        assert all("ambiguous" in item.reason for item in results)


def test_two_faces_inside_one_person_are_ambiguous(engine, frame):
    engine.inspect.return_value = [FaceSample((10, 10, 35, 35), feature()), FaceSample((55, 10, 35, 35), feature(100))]
    for _ in range(4):
        assert engine.update(frame, [track()])[0].status == "unknown"


def test_owner_and_stranger_get_independent_temporal_results(engine, frame):
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature()), FaceSample((170, 10, 40, 40), feature(100))]
    tracks = [track(), track(2, (150, 0, 100, 140))]
    for _ in range(3):
        results = engine.update(frame, tracks)
    assert [item.status for item in results] == ["owner", "stranger"]


def test_track_candidates_do_not_trigger_inference(engine, frame):
    assert engine.update(frame, [track(state="candidate")])[0].status == "unknown"
    engine.inspect.assert_not_called()


def test_dead_tracks_are_removed_from_cache(engine, frame):
    engine.update(frame, [track()])
    assert engine._states
    assert engine.update(frame, []) == []
    assert not engine._states


def test_profile_deletion_invalidates_cached_owner(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.profile.delete()
    result = engine.update(frame, [track()])[0]
    assert result.status == "unknown"
    assert "profile absent" in result.reason
    assert not engine._states


def test_profile_replacement_requires_reconfirmation(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.profile.enroll(samples())
    assert engine.update(frame, [track()])[0].status == "unknown"


def test_inference_failure_clears_previous_identity(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.inspect.side_effect = IdentityError("Model error")
    with pytest.raises(IdentityError):
        engine.update(frame, [track()])
    assert not engine._states


def test_registration_requires_exactly_one_face(engine, frame):
    engine.inspect.return_value = []
    with pytest.raises(IdentityError, match="Лицо не найдено"):
        engine.enrollment_sample(frame)
    engine.inspect.return_value = [FaceSample((0, 0, 40, 40), feature())] * 2
    with pytest.raises(IdentityError, match="только один"):
        engine.enrollment_sample(frame)


def test_registration_returns_independent_embedding_copy(engine, frame):
    sample = engine.enrollment_sample(frame)
    sample[:] = 0
    assert engine.inspect.return_value[0].embedding[0] == 1


def test_missing_models_actionable_without_network(tmp_path, frame):
    identity = FaceIdentity(OwnerProfile(tmp_path), face_model=tmp_path / "missing.onnx")
    with pytest.raises(IdentityError, match="Не найдена модель"):
        identity.inspect(frame)


def test_models_load_lazily_and_only_once(tmp_path, monkeypatch, frame):
    face_path, recognition_path = tmp_path / "face.onnx", tmp_path / "recognition.onnx"
    face_path.touch()
    recognition_path.touch()
    detector = Mock()
    detector.detect.return_value = (0, None)
    factory = Mock(return_value=detector)
    recognizer = Mock()
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", factory)
    monkeypatch.setattr(cv2.FaceRecognizerSF, "create", Mock(return_value=recognizer))
    identity = FaceIdentity(OwnerProfile(tmp_path), face_model=face_path, recognition_model=recognition_path)
    factory.assert_not_called()
    assert identity.inspect(frame) == []
    assert identity.inspect(frame) == []
    factory.assert_called_once()
    detector.setInputSize.assert_called_with((320, 240))


def test_face_model_output_aligned_then_normalized(engine, frame):
    engine = FaceIdentity(engine.profile)
    engine._detector = Mock()
    engine._recognizer = Mock()
    face = np.array([20, 20, 80, 80, 40, 40, 70, 40, 55, 55, 40, 75, 70, 75, .95], dtype=np.float32)
    engine._detector.detect.return_value = (1, np.array([face]))
    engine._recognizer.alignCrop.return_value = frame[:112, :112]
    engine._recognizer.feature.return_value = feature().reshape(1, 128) * 3
    results = engine.inspect(frame)
    assert len(results) == 1
    assert results[0].box == (20, 20, 80, 80)
    np.testing.assert_array_equal(results[0].embedding, feature())


def test_native_model_error_translates_to_identity_error(engine, frame):
    engine = FaceIdentity(engine.profile)
    engine._detector = Mock()
    engine._recognizer = Mock()
    engine._detector.detect.side_effect = cv2.error("native problem")
    with pytest.raises(IdentityError, match="обработать"):
        engine.inspect(frame)


@pytest.mark.parametrize("kwargs", [
    {"threshold": 0}, {"threshold": 1.1}, {"threshold": float("nan")},
    {"margin": -1}, {"margin": .5}, {"confirm_frames": True},
    {"interval_frames": 0}, {"max_age": float("inf")},
])
def test_invalid_identification_settings_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        FaceIdentity(OwnerProfile(tmp_path), **kwargs)


def test_default_models_are_local_relative_paths():
    assert DEFAULT_FACE_MODEL == "models/face_detection_yunet_2023mar.onnx"


def test_legacy_profile_cannot_mix_grayscale_and_sface_templates(profile):
    np.savez(profile.path, version=np.array([1]), templates=np.stack(samples()))
    with pytest.raises(IdentityError, match="Зарегистрируйте владельца заново"):
        profile.load()


def test_profile_persists_and_checks_embedding_algorithm(profile):
    with np.load(profile.path, allow_pickle=False) as archive:
        assert archive["version"].tolist() == [2]
        assert archive["algorithm"].tolist() == ["opencv-sface-2021dec"]
    np.savez(profile.path, version=np.array([2]), algorithm=np.array(["grayscale"]), templates=np.stack(samples()))
    with pytest.raises(IdentityError, match="повреждён"):
        profile.load()


def test_missing_default_models_never_create_weak_identity_fallback(tmp_path, monkeypatch, frame, caplog):
    from workplace_guard import identity as module

    monkeypatch.setattr(module, "resolve_model_path", lambda path: tmp_path / Path(path).name)
    cascade_factory = Mock(side_effect=AssertionError("Haar cannot provide identity embeddings"))
    monkeypatch.setattr(cv2, "CascadeClassifier", cascade_factory)
    with pytest.raises(IdentityError, match="Не найдена модель"):
        FaceIdentity(OwnerProfile(tmp_path)).inspect(frame)
    assert str(tmp_path / Path(DEFAULT_FACE_MODEL).name) in caplog.text
    cascade_factory.assert_not_called()


def test_frozen_unicode_onnx_models_are_passed_as_bytes(tmp_path, monkeypatch):
    import sys

    bundle = tmp_path / "Приложения владельца" / "_internal"
    model_directory = bundle / "models"
    model_directory.mkdir(parents=True)
    face_bytes, recognition_bytes = b"detector model", b"recognition model"
    (model_directory / "face_detection_yunet_2023mar.onnx").write_bytes(face_bytes)
    (model_directory / "face_recognition_sface_2021dec.onnx").write_bytes(recognition_bytes)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    detector_factory, recognizer_factory = Mock(), Mock()
    monkeypatch.setattr(cv2.FaceDetectorYN, "create", detector_factory)
    monkeypatch.setattr(cv2.FaceRecognizerSF, "create", recognizer_factory)
    FaceIdentity(OwnerProfile(tmp_path)).validate_models()
    for factory, expected in ((detector_factory, face_bytes), (recognizer_factory, recognition_bytes)):
        args = factory.call_args.args
        assert args[0] == "onnx"
        assert args[1].dtype == np.uint8 and args[1].tobytes() == expected
        assert args[2].size == 0
        assert not any(str(bundle) in str(item) for item in args)


def test_actual_haar_cascade_loads_from_frozen_unicode_path(tmp_path, monkeypatch):
    import sys
    from workplace_guard.identity import load_face_cascade

    xml = (Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml").read_bytes()
    bundle = tmp_path / "Кириллица" / "_internal"
    cascade_path = bundle / "cv2/data/haarcascade_frontalface_default.xml"
    cascade_path.parent.mkdir(parents=True)
    cascade_path.write_bytes(xml)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    cascade = load_face_cascade()
    assert not cascade.empty()
    assert len(cascade.detectMultiScale(np.zeros((64, 64), dtype=np.uint8))) == 0


def test_missing_cascade_message_is_actionable_and_log_has_exact_path(tmp_path, monkeypatch, caplog):
    from workplace_guard import identity as module

    missing = tmp_path / "Нет файла" / "haarcascade_frontalface_default.xml"
    monkeypatch.setattr(module, "resolve_haar_cascade_path", lambda: missing)
    with pytest.raises(IdentityError, match="Восстановите файлы приложения"):
        module.load_face_cascade()
    assert str(missing) in caplog.text
    assert "FileNotFoundError" in caplog.text


def test_corrupt_cascade_is_reported_without_native_filename_loading(tmp_path, monkeypatch):
    from workplace_guard import identity as module

    invalid = tmp_path / "bad.xml"
    invalid.write_text("not an OpenCV cascade", encoding="utf-8")
    monkeypatch.setattr(module, "resolve_haar_cascade_path", lambda: invalid)
    with pytest.raises(IdentityError, match="файл обнаружения лиц"):
        module.load_face_cascade()


def test_corrupt_onnx_logs_paths_and_leaves_no_half_loaded_identity(tmp_path, caplog):
    directory = tmp_path / "Повреждённые модели"
    directory.mkdir()
    detector, recognizer = directory / "face.onnx", directory / "recognizer.onnx"
    detector.write_bytes(b"not an ONNX model")
    recognizer.write_bytes(b"not an ONNX model either")
    engine = FaceIdentity(OwnerProfile(tmp_path), face_model=detector, recognition_model=recognizer)
    with pytest.raises(IdentityError, match="Не удалось загрузить модели"):
        engine.validate_models()
    assert str(detector) in caplog.text and str(recognizer) in caplog.text
    assert engine._detector is None and engine._recognizer is None


@pytest.mark.parametrize("poor_sample", [[], [FaceSample((20, 10, 40, 40), feature()*.41 + feature(100)*np.sqrt(1-.41**2))]])
def test_confirmed_identity_survives_one_poor_frame_but_hold_expires_without_inference(engine, frame, poor_sample):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.clock.return_value = 10.2
    engine.inspect.return_value = poor_sample
    assert engine.update(frame, [track()])[0].status == "owner"
    engine.interval_frames = 20
    engine.clock.return_value = 12.1
    assert engine.update(frame, [track()])[0].status == "unknown"
    assert engine.inspect.call_count == 4


def test_sustained_opposing_identity_revokes_owner_without_waiting_for_hold(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature(100))]
    observed = []
    for moment in (10.1, 10.2, 10.3, 10.9):
        engine.clock.return_value = moment
        observed.append(engine.update(frame, [track()])[0].status)
    assert observed == ["owner", "owner", "stranger", "stranger"]
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature())]
    engine.clock.return_value = 11.0
    # One accidental owner score must neither cancel a confirmed stranger nor
    # authorize SAFE; the returning owner still earns a fresh temporal window.
    assert engine.update(frame, [track()])[0].status == "stranger"
    engine.clock.return_value = 11.8
    assert engine.update(frame, [track()])[0].status == "stranger"
    assert engine.update(frame, [track()])[0].status == "owner"


def test_missing_face_interrupts_opposing_confirmation(engine, frame):
    for _ in range(3):
        engine.update(frame, [track()])
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature(100))]
    engine.update(frame, [track()])
    engine.update(frame, [track()])
    engine.inspect.return_value = []
    engine.update(frame, [track()])
    engine.clock.return_value = 11.0
    engine.inspect.return_value = [FaceSample((20, 10, 40, 40), feature(100))]
    assert [engine.update(frame, [track()])[0].status for _ in range(3)] == ["owner", "owner", "stranger"]


def test_negative_calibration_survives_owner_sample_changes_without_saving_other_face(tmp_path):
    profile = OwnerProfile(tmp_path)
    owner_samples = [feature() + feature(i)*.5 for i in range(1, 5)]
    other = feature()*.73 + feature(100)*np.sqrt(1-.73**2)
    profile.enroll(owner_samples, negatives=[other])
    original = profile.metadata()
    profile.add_samples([feature() + feature(5)*.5])
    assert profile.metadata()["threshold"] >= original["threshold"]
    assert profile.metadata()["negative_calibration_stale"] is True
    profile.remove_sample(0)
    assert profile.metadata()["threshold"] >= original["threshold"]
    with np.load(profile.path, allow_pickle=False) as archive:
        assert set(archive.files) == {"version", "algorithm", "templates", "metadata"}
    profile.add_samples([feature() + feature(6)*.5], negatives=[other])
    assert profile.metadata()["negative_calibration_stale"] is False


@pytest.mark.parametrize("metadata", [[], None, "invalid", {"threshold": True}, {"threshold": float("nan")},
                                     {"threshold": .45, "negative_max": "bad"}])
def test_invalid_metadata_has_actionable_error_instead_of_attribute_error(profile, metadata):
    import json
    templates = profile.load()
    np.savez(profile.path, version=np.array([2]), algorithm=np.array(["opencv-sface-2021dec"]),
             templates=templates, metadata=np.array([json.dumps(metadata)]))
    with pytest.raises(IdentityError, match="Метаданные"):
        profile.metadata()


def test_calibrated_threshold_is_bounded_and_can_be_disabled(profile, frame, monkeypatch):
    assert .45 <= profile.metadata()["threshold"] <= .8
    calibrated = FaceIdentity(profile, threshold=.45, use_calibration=True, interval_frames=1)
    manual = FaceIdentity(profile, threshold=.45, use_calibration=False, interval_frames=1)
    for engine in (calibrated, manual):
        monkeypatch.setattr(engine, "inspect", Mock(return_value=[]))
        engine.update(frame, [track()])
    assert calibrated.threshold == profile.metadata()["threshold"]
    assert manual.threshold == .45


@pytest.mark.parametrize("problem, message", [("small", "Подойдите ближе"), ("dark", "Слишком темно"),
                                            ("blur", "Не двигайтесь"), ("turned", "Посмотрите прямо"),
                                            ("two_faces", "одно лицо")])
def test_native_enrollment_rejects_poor_capture_before_sface(profile, frame, problem, message):
    engine = FaceIdentity(profile)
    engine._detector, engine._recognizer = Mock(), Mock()
    face = np.array([20, 20, 80, 80, 40, 40, 70, 40, 55, 55, 40, 75, 70, 75, .95], dtype=np.float32)
    if problem == "small":
        face[2:4] = 20
    elif problem == "dark":
        frame = np.full_like(frame, 10)
    elif problem == "blur":
        frame = np.full_like(frame, 120)
    elif problem == "turned":
        face[8] = 75
    engine._detector.detect.return_value = (1, np.array([face] * (2 if problem == "two_faces" else 1)))
    with pytest.raises(IdentityError, match=message):
        engine.enrollment_sample(frame)
    engine._recognizer.alignCrop.assert_not_called()
    engine._recognizer.feature.assert_not_called()
