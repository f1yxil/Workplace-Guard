from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import main
from workplace_guard.camera import Camera, CameraError
from workplace_guard.detection import Detection, DetectorError
from workplace_guard.tracking import PersonTracker, TrackingConfig


def test_developer_cli_sets_cpu_budget_before_model_setup(monkeypatch):
    import sys
    from types import SimpleNamespace
    runtime = SimpleNamespace(set_num_threads=Mock())
    monkeypatch.setitem(sys.modules, "torch", runtime)
    model = Mock()
    monkeypatch.setattr("workplace_guard.yolo_detector.YOLOPersonDetector", Mock(return_value=model))
    assert main.create_detector(main.parse_args(["--cli"])) is model
    runtime.set_num_threads.assert_called_once_with(2)


@pytest.mark.parametrize(
    "option",
    [
        "--camera-index=-1",
        "--width=0",
        "--height=-1",
        "--hog-threshold=nan",
        "--hog-threshold=inf",
        "--hog-threshold=-inf",
    ],
)
def test_cli_rejects_invalid_values(option: str) -> None:
    with pytest.raises(SystemExit) as error:
        main.parse_args([option])

    assert error.value.code == 2


@pytest.mark.parametrize("threshold", [-1.5, 0.5, 2.0])
def test_cli_accepts_finite_svm_scores(threshold: float) -> None:
    args = main.parse_args(
        ["--camera-index=2", "--width=640", "--height=480", f"--hog-threshold={threshold}"]
    )

    assert (args.camera_index, args.width, args.height) == (2, 640, 480)
    assert args.hog_threshold == threshold


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> dict:
    frame = np.zeros((160, 128, 3), dtype=np.uint8)
    capture = Mock()
    capture.isOpened.return_value = True
    # A second iteration should fail immediately instead of hanging a test.
    capture.read.side_effect = [(True, frame), CameraError("unexpected second frame")]
    camera_factory = Mock(return_value=Camera(capture=capture))
    detector = Mock()
    detector.detect.return_value = [Detection((10, 40, 30, 80), 0.85)]
    detector_factory = Mock(return_value=detector)
    yolo_factory = Mock(return_value=detector)
    monkeypatch.setattr("workplace_guard.camera.Camera", camera_factory)
    monkeypatch.setattr("workplace_guard.detection.HOGPersonDetector", detector_factory)
    monkeypatch.setattr("workplace_guard.yolo_detector.YOLOPersonDetector", yolo_factory)
    # Legacy overlay tests use a one-frame runtime; temporal behavior is covered
    # independently in tests/test_tracking.py.
    monkeypatch.setattr(
        main, "create_tracker",
        Mock(return_value=PersonTracker(TrackingConfig(confirm_frames=1, pose_threshold=0))),
    )

    gui = {}
    for name in ("namedWindow", "imshow", "waitKey", "getWindowProperty", "destroyAllWindows"):
        gui[name] = Mock()
        monkeypatch.setattr(cv2, name, gui[name])
    gui["waitKey"].return_value = ord("q")
    gui["getWindowProperty"].return_value = 1.0
    return {
        "capture": capture,
        "camera_factory": camera_factory,
        "detector": detector,
        "detector_factory": detector_factory,
        "yolo_factory": yolo_factory,
        "frame": frame,
        **gui,
    }


@pytest.mark.parametrize("key, visible", [(ord("q"), 1.0), (27, 1.0), (-1, 0.0)])
def test_run_draws_and_releases_resources_on_exit(
    fake_runtime: dict, key: int, visible: float
) -> None:
    fake_runtime["waitKey"].return_value = key
    fake_runtime["getWindowProperty"].return_value = visible
    args = main.parse_args(["--detector=hog", "--camera-index=2", "--hog-threshold=1.2"])

    main.run(args)

    fake_runtime["detector_factory"].assert_called_once_with(1.2)
    fake_runtime["capture"].read.assert_called_once()
    fake_runtime["detector"].detect.assert_called_once()
    fake_runtime["imshow"].assert_called_once()
    assert np.any(fake_runtime["frame"])  # Detection and status overlays were drawn.
    fake_runtime["capture"].release.assert_called_once()
    fake_runtime["destroyAllWindows"].assert_called_once()


def test_run_releases_camera_and_windows_when_detector_raises(fake_runtime: dict) -> None:
    fake_runtime["detector"].detect.side_effect = cv2.error("detector failed")

    with pytest.raises(cv2.error, match="detector failed"):
        main.run(main.parse_args([]))

    fake_runtime["capture"].release.assert_called_once()
    fake_runtime["destroyAllWindows"].assert_called_once()


def test_main_treats_destroyed_window_as_normal_exit(
    fake_runtime: dict, capsys: pytest.CaptureFixture
) -> None:
    fake_runtime["waitKey"].return_value = -1
    fake_runtime["getWindowProperty"].side_effect = cv2.error("NULL guiReceiver")

    assert main.main([]) == 0

    fake_runtime["capture"].release.assert_called_once()
    fake_runtime["destroyAllWindows"].assert_called_once()
    assert not capsys.readouterr().err


@pytest.mark.parametrize("error_type", [CameraError, DetectorError, ValueError, cv2.error])
def test_main_reports_runtime_errors_to_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, error_type: type
) -> None:
    monkeypatch.setattr(main, "run", Mock(side_effect=error_type("test failure")))

    assert main.main([]) == 1
    output = capsys.readouterr()
    assert "test failure" in output.err
    assert not output.out


def test_main_treats_keyboard_interrupt_as_normal_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "run", Mock(side_effect=KeyboardInterrupt))

    assert main.main([]) == 0


@pytest.mark.parametrize(
    "option",
    [
        "--camera-backend=missing",
        "--open-timeout=0",
        "--open-timeout=-1",
        "--open-timeout=nan",
        "--open-timeout=inf",
        "--read-timeout=0",
        "--read-timeout=-1",
        "--read-timeout=nan",
        "--read-timeout=inf",
        "--max-camera-index=-1",
    ],
)
def test_cli_rejects_invalid_diagnostic_and_timeout_options(option: str) -> None:
    with pytest.raises(SystemExit) as error:
        main.parse_args([option])
    assert error.value.code == 2


def test_cli_camera_defaults_and_explicit_controls(fake_runtime: dict) -> None:
    defaults = main.parse_args([])
    assert defaults.camera_backend == "auto"
    assert defaults.open_timeout == 5
    assert defaults.read_timeout == 3
    assert defaults.max_camera_index == 4
    assert not defaults.diagnose_cameras
    assert not defaults.benchmark_models
    assert main.parse_args(["--benchmark-models", "--benchmark-seconds", "2"]).benchmark_models

    main.run(
        main.parse_args(
            ["--camera-index=2", "--camera-backend=msmf", "--open-timeout=7", "--read-timeout=2"]
        )
    )
    fake_runtime["camera_factory"].assert_called_once_with(
        2, 640, 480, backend="msmf", open_timeout=7, read_timeout=2, fps=30, auto_mode=True
    )


@pytest.mark.parametrize("availability, expected_code", [([False, True], 0), ([False], 1), ([], 1)])
def test_main_diagnostics_skip_detector_and_gui(
    monkeypatch: pytest.MonkeyPatch, availability: list[bool], expected_code: int
) -> None:
    from workplace_guard.diagnostics import CameraProbeResult

    diagnose = Mock(
        return_value=[CameraProbeResult(index, "msmf", opened, "test") for index, opened in enumerate(availability)]
    )
    run = Mock()
    detector = Mock()
    gui = Mock()
    monkeypatch.setattr("workplace_guard.diagnostics.diagnose_cameras", diagnose)
    monkeypatch.setattr(main, "run", run)
    monkeypatch.setattr("workplace_guard.detection.HOGPersonDetector", detector)
    monkeypatch.setattr("workplace_guard.yolo_detector.YOLOPersonDetector", detector)
    for name in ("namedWindow", "imshow", "waitKey", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, gui)

    assert main.main(
        [
            "--diagnose-cameras", "--max-camera-index=2", "--camera-backend=msmf",
            "--open-timeout=7", "--read-timeout=2", "--width=320", "--height=240",
        ]
    ) == expected_code

    diagnose.assert_called_once_with(
        max_index=2, width=320, height=240, backend="msmf", open_timeout=7, read_timeout=2
    )
    run.assert_not_called()
    detector.assert_not_called()
    gui.assert_not_called()


@pytest.mark.parametrize("option", [
    "--detector=missing", "--confidence=-0.1", "--confidence=1.1",
    "--confidence=nan", "--confidence=inf", "--imgsz=0", "--imgsz=333",
])
def test_cli_rejects_invalid_yolo_options(option: str) -> None:
    with pytest.raises(SystemExit) as error:
        main.parse_args([option])
    assert error.value.code == 2


def test_yolo_is_default_and_receives_cli_settings(fake_runtime: dict) -> None:
    assert main.parse_args([]).detector == "yolo"
    main.run(main.parse_args([
        "--detector=yolo", "--model=models/custom.pt", "--confidence=0.45",
        "--imgsz=640", "--device=cpu",
    ]))
    fake_runtime["yolo_factory"].assert_called_once_with(
        model_path="models/custom.pt", confidence_threshold=0.45, imgsz=640, device="cpu",
    )
    fake_runtime["detector_factory"].assert_not_called()


@pytest.mark.parametrize("detector_name, score_label", [("yolo", "confidence"), ("hog", "score")])
def test_overlay_contains_people_fps_and_correct_score_label(
    monkeypatch: pytest.MonkeyPatch, fake_runtime: dict, detector_name: str, score_label: str,
) -> None:
    put_text = Mock()
    rectangle = Mock()
    monkeypatch.setattr(cv2, "putText", put_text)
    monkeypatch.setattr(cv2, "rectangle", rectangle)
    main.run(main.parse_args([f"--detector={detector_name}"]))
    labels = [call.args[1] for call in put_text.call_args_list]
    assert any(f"person | {score_label}:" in label for label in labels)
    assert any("People: 1" in label and "FPS:" in label for label in labels)
    rectangle.assert_called_once()


def test_yolo_load_error_does_not_open_camera_or_silently_switch_to_hog(
    fake_runtime: dict, capsys: pytest.CaptureFixture,
) -> None:
    fake_runtime["yolo_factory"].side_effect = DetectorError("test weights unavailable")
    assert main.main(["--detector=yolo"]) == 1
    fake_runtime["camera_factory"].assert_not_called()
    fake_runtime["detector_factory"].assert_not_called()
    assert "test weights unavailable" in capsys.readouterr().err
