"""No physical hardware: the developer order probe must use one owned capture."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.check_camera_configuration import run_check
from workplace_guard.camera import CameraError


def test_order_probe_uses_one_explicit_capture_no_auto_search_or_models():
    camera = SimpleNamespace(_capture=object(), info={'applied': {
        'frame_width':1920,'frame_height':1080,'fourcc':'MJPG'}})
    context = Mock()
    context.__enter__ = Mock(return_value=camera)
    context.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=context)
    measure = Mock(return_value={'frames': 30, 'device_fps':30.})
    manager = SimpleNamespace(snapshot=lambda index: {
        'state':'CLOSED','open_calls':1,'release_calls':1,
        'capture_process': {'pid':13, 'exit_confirmed':True, 'exit_code':0,
                            'native_released':True, 'forced':False}})
    result = run_check(camera_factory=factory, measure=measure, manager=manager)
    assert result['passed'] and not result['owner_profile_modified']
    assert not result['production_default_changed'] and not result['exposure_changed']
    assert factory.call_count == context.__exit__.call_count == 1
    assert factory.call_args.kwargs['configuration_order'] == 'format-first'
    assert factory.call_args.kwargs['backend'] == 'dshow'
    assert factory.call_args.kwargs['auto_mode'] is False
    measure.assert_called_once_with(camera._capture,10.)


def test_shutdown_failure_is_not_a_successful_release_or_a_reason_to_retry():
    factory = Mock(side_effect=CameraError('pending native IO',code='shutdown_failed'))
    manager = SimpleNamespace(snapshot=lambda index: {'state':'SHUTDOWN_FAILED','release_calls':1})
    result = run_check(camera_factory=factory, manager=manager)
    assert not result['passed'] and factory.call_count == 1
    assert result['errors'][0]['code'] == 'shutdown_failed'


@pytest.mark.parametrize('order,seconds',[('other',1),('format-first',0),('fps-first',61)])
def test_invalid_experiment_never_opens_hardware(order,seconds):
    factory = Mock()
    with pytest.raises(ValueError):
        run_check(order=order,seconds=seconds,camera_factory=factory)
    factory.assert_not_called()
