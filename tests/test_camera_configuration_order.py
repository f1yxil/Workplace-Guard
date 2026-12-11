"""Developer-only negotiation experiments; all driver/native calls are fakes."""
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard import camera as cameras
from workplace_guard.camera_lifecycle import CameraManager


class Provider:
    def __init__(self, negotiated_fps=30):
        self.values = {cv2.CAP_PROP_FRAME_WIDTH: 640., cv2.CAP_PROP_FRAME_HEIGHT: 480.,
            cv2.CAP_PROP_FPS: 5., cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*'YUY2'),
            cv2.CAP_PROP_BUFFERSIZE: 0.}
        self.negotiated_fps = negotiated_fps
        self.calls = []
        self.codecs_set = 0
        self.release = Mock()

    def get(self, prop):
        return self.values.get(prop, -1.)

    def set(self, prop, value):
        self.calls.append((prop, value))
        self.values[prop] = value
        if prop == cv2.CAP_PROP_FOURCC:
            self.codecs_set += 1
            self.values[cv2.CAP_PROP_FRAME_WIDTH] = 1920.
            self.values[cv2.CAP_PROP_FRAME_HEIGHT] = 1080.
            if self.codecs_set == 1:
                self.values[cv2.CAP_PROP_FPS] = self.negotiated_fps
        elif prop == cv2.CAP_PROP_FPS:
            self.values[cv2.CAP_PROP_FOURCC] = cv2.VideoWriter_fourcc(*'YUY2')
        return True

    def isOpened(self):
        return True

    def getBackendName(self):
        return 'DSHOW'

    def read(self):
        time.sleep(.001)
        return True, np.zeros((16,32,3), np.uint8)


def run_native_fake(monkeypatch, provider, order=None, backend=cv2.CAP_DSHOW):
    factory = Mock(return_value=provider)
    monkeypatch.setattr(cameras.cv2, 'VideoCapture', factory)
    messages = []
    connection = Mock()
    connection.send.side_effect = messages.append
    connection.recv.return_value = 'stop'
    previous = signal.getsignal(signal.SIGINT)
    try:
        cameras._capture_worker(connection, 0, backend, 1920, 1080, 30, 'MJPG', 1., order)
    finally:
        signal.signal(signal.SIGINT, previous)
    return factory, messages


@pytest.mark.parametrize('order', [None,'format-first'])
def test_format_first_does_not_call_fps_setter_when_negotiated_mode_is_already_30(monkeypatch,order):
    provider = Provider(30)
    factory, messages = run_native_fake(monkeypatch, provider, order)
    factory.assert_called_once_with(0, cv2.CAP_DSHOW)
    assert provider.calls[0] == (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    assert not any(prop == cv2.CAP_PROP_FPS for prop, value in provider.calls)
    assert not any(prop in {cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT}
                   for prop,value in provider.calls), 'The codec selected the requested resolution already'
    mode = next(payload for kind,payload in messages if kind == 'mode')
    assert mode['configuration_order_requested'] == (order or 'backend-default')
    assert mode['configuration_order_selected'] == 'format-first'
    assert mode['applied']['fps'] == 30 and mode['applied']['fourcc'] == 'MJPG'
    assert 'fps' in mode['unchanged']
    assert 'fps_initial' not in mode['accepted']
    assert not any(kind == 'stage' and 'fps_initial' in payload for kind,payload in messages)
    assert any(kind == 'ready' for kind,payload in messages)
    provider.release.assert_called_once()


@pytest.mark.parametrize('order', [None,'format-first'])
def test_format_first_still_requests_30_from_15_and_repairs_codec_if_fps_reset_it(monkeypatch,order):
    provider = Provider(15)
    _, messages = run_native_fake(monkeypatch, provider, order)
    assert provider.calls[0][0] == cv2.CAP_PROP_FOURCC
    assert provider.calls.count((cv2.CAP_PROP_FPS,30)) == 1
    assert provider.calls[-1] == (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    mode = next(payload for kind,payload in messages if kind == 'mode')
    assert mode['accepted']['fps'] and mode['accepted']['fourcc_reapplied']
    assert mode['applied']['fps'] == 30 and mode['applied']['fourcc'] == 'MJPG'
    assert mode['configuration_strategy'] == 'standard'


def test_explicit_legacy_directshow_configuration_requests_fps_before_codec(monkeypatch):
    provider = Provider(30)
    _, messages = run_native_fake(monkeypatch, provider, 'fps-first')
    assert provider.calls[0] == (cv2.CAP_PROP_FPS,30)
    mode = next(payload for kind,payload in messages if kind == 'mode')
    assert mode['configuration_order_requested'] == 'fps-first'
    assert mode['configuration_order_selected'] == 'fps-first'
    assert mode['configuration_strategy'] == 'fps_before_compression'


@pytest.mark.parametrize('options', [
    {'configuration_order':'unknown'}, {'configuration_order':False},
    {'configuration_order':[]}, {'configuration_order':{}},
    {'configuration_order':'format-first','backend':'auto'},
    {'configuration_order':'format-first','backend':'msmf'},
    {'configuration_order':'format-first','backend':'avfoundation'},
    {'configuration_order':'format-first','backend':'dshow','auto_mode':True},
    {'configuration_order':'format-first','backend':'dshow','capture':Mock()},
])
def test_invalid_or_nonexplicit_experiment_never_acquires_or_opens_a_camera(monkeypatch, options):
    manager = Mock()
    native = Mock()
    mode_search = Mock()
    monkeypatch.setattr(cameras,'CAMERA_MANAGER',manager)
    monkeypatch.setattr(cameras,'_ProcessCapture',native)
    monkeypatch.setattr('workplace_guard.camera_modes.open_camera_mode',mode_search)
    with pytest.raises(ValueError):
        cameras.Camera(**({'backend':'dshow'}|options))
    manager.acquire.assert_not_called()
    native.assert_not_called()
    mode_search.assert_not_called()


@pytest.mark.parametrize('order', ['format-first','fps-first'])
def test_camera_forwards_explicit_order_without_automatic_negotiation_or_fallback(monkeypatch,order):
    capture = Mock(info={})
    factory = Mock(return_value=capture)
    # This boundary test substitutes the complete native capture; no spawn or
    # OS API is used, so selecting Windows here is safe on a Mac test runner.
    monkeypatch.setattr(cameras.sys, 'platform', 'win32')
    monkeypatch.setattr(cameras,'_ProcessCapture',factory)
    with cameras.Camera(backend='dshow',auto_mode=False,configuration_order=order) as camera:
        assert camera.backend == 'dshow'
    factory.assert_called_once()
    assert factory.call_args.kwargs['configuration_order'] == order
    capture.release.assert_called_once()


@pytest.mark.parametrize('order', [None,'format-first','fps-first'])
def test_only_explicit_order_adds_ninth_spawn_argument(monkeypatch,order):
    context = Mock()
    context.Pipe.return_value = (Mock(),Mock())
    process = Mock(name='camera-process')
    process.pid = 12345
    process.exitcode = 0
    monkeypatch.setattr(cameras, 'wait_handles', lambda handles, timeout: handles)
    context.Process.return_value = process
    monkeypatch.setattr(cameras.mp,'get_context',Mock(return_value=context))
    monkeypatch.setattr(cameras.threading,'Thread',Mock())
    monkeypatch.setattr(cameras,'CAMERA_MANAGER',CameraManager())
    monkeypatch.setattr(cameras._ProcessCapture,'_wait_for_frame',
                        Mock(return_value=np.zeros((8,8,3),np.uint8)))
    capture = cameras._ProcessCapture(index=0,backend='dshow',width=1920,height=1080,
        fps=30,fourcc='MJPG',open_timeout=5,read_timeout=3,configuration_order=order)
    try:
        args = context.Process.call_args.kwargs['args']
        assert len(args) == (8 if order is None else 9)
        if order is not None:
            assert args[-1] == order
        assert capture.info['configuration_order_selected'] == (order or 'format-first')
    finally:
        capture.release()


def test_invalid_direct_process_option_is_rejected_before_pipe_or_lease(monkeypatch):
    context = Mock()
    manager = Mock()
    monkeypatch.setattr(cameras.mp,'get_context',context)
    monkeypatch.setattr(cameras,'CAMERA_MANAGER',manager)
    with pytest.raises(ValueError):
        cameras._ProcessCapture(index=0,backend='msmf',width=1920,height=1080,
            fps=30,fourcc='MJPG',open_timeout=5,read_timeout=3,configuration_order='format-first')
    context.assert_not_called()
    manager.acquire.assert_not_called()


def test_invalid_native_order_is_reported_without_constructing_video_capture(monkeypatch):
    factory, messages = run_native_fake(monkeypatch, Provider(), 'not-an-order')
    factory.assert_not_called()
    assert any(kind == 'error' and 'configuration_order' in payload for kind,payload in messages)


@pytest.mark.parametrize('backend', [cv2.CAP_MSMF, cv2.CAP_AVFOUNDATION, cv2.CAP_ANY])
def test_other_backend_default_order_is_unchanged(monkeypatch,backend):
    provider = Provider(30)
    _, messages = run_native_fake(monkeypatch, provider, backend=backend)
    assert provider.calls[0][0] == cv2.CAP_PROP_FOURCC
    mode = next(payload for kind,payload in messages if kind == 'mode')
    assert mode['configuration_order_requested'] == 'backend-default'
    assert mode['configuration_order_selected'] == 'format-first'
    assert 'fps_initial' not in mode['accepted']


def test_stress_source_import_loads_qt_before_cv_without_activating_camera():
    script = Path(__file__).resolve().parents[1]/'scripts'/'camera_stress.py'
    code = textwrap.dedent('''
        import builtins,runpy,sys
        original = builtins.__import__
        def checked(name,*args,**kwargs):
            if name == 'cv2':
                assert 'PySide6.QtCore' in sys.modules, 'OpenCV loaded before QtCore'
            module = original(name,*args,**kwargs)
            if name == 'cv2':
                def forbidden(*a,**k):
                    raise AssertionError('Importing the stress tool opened a camera')
                module.VideoCapture = forbidden
            return module
        builtins.__import__ = checked
        runpy.run_path(sys.argv[1],run_name='stress_import_smoke')
        print('QT_FIRST_NO_CAMERA')
    ''')
    result = subprocess.run([sys.executable,'-c',code,str(script)],
                            capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=20)
    assert result.returncode == 0, result.stdout+result.stderr
    assert 'QT_FIRST_NO_CAMERA' in result.stdout
