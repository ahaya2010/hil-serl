"""Synthetic D405 frames and HID reports only. No physical devices are opened."""

import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from rokae_force import operator_io as op


def motion(io, x):
    io._on_motion(NS(x=x, y=0, z=0, roll=0, pitch=0, yaw=0))


def test_deadzone_and_bounds():
    axes = op.axes_action([-1.2, -0.54, -0.08, 0.08, 0.54, 1.2])
    np.testing.assert_allclose(axes, [-1, -.5, 0, 0, .5, 1], atol=1e-7)
    assert axes.dtype == np.float32
    with pytest.raises(ValueError):
        op.axes_action([np.nan] * 6)


def test_hold_manual_policy_and_operator_stop():
    io = op.Operator("extract")
    io._draw = Mock()

    def poll(key=""):
        io._draw.return_value = key
        return io.poll(None)[0]

    assert not poll().any() and io.holding
    assert not poll(" ").any() and not io.holding
    motion(io, 0.54)
    np.testing.assert_allclose(poll(), [.5, 0, 0, 0, 0, 0], atol=1e-7)
    assert not poll("r").any() and io.holding
    motion(io, 0)
    assert poll("r") is None and not io.holding
    motion(io, -1)
    motion(io, 0)  # brief gesture between polls still takes over
    assert not poll().any()
    assert poll("r") is None
    motion(io, 1)
    assert poll()[0] == 1
    assert not poll(" ").any() and io.holding
    assert not poll(" ").any() and io.holding
    motion(io, 0)
    assert poll("r") is None
    for key in "yfx":
        assert not poll(key).any() and io.holding


def test_motion_loss_cannot_be_refreshed_by_cached_hid_read(monkeypatch):
    io = op.Operator()
    motion(io, 1)
    stamp = io._motion[1]
    monkeypatch.setattr(op.time, "monotonic_ns", lambda: stamp + op.ACTIVE_NS + 1)
    with pytest.raises(TimeoutError, match="lost active"):
        io.poll(None)


def test_frame_contract_and_duplicate_guard():
    io = op.Operator()
    raw = np.zeros((480, 640, 3), np.uint8)
    raw[70:262, 240:432] = [24, 56, 94]
    color = NS(get_frame_number=lambda: 73, get_data=lambda: raw)
    frame = NS(get_color_frame=lambda: color)
    io._pipeline = NS(wait_for_frames=lambda timeout: frame)
    with pytest.raises(RuntimeError, match="stalled"):
        io._capture()
    rgb, stamp, number = io.image()
    assert 0 < stamp <= time.monotonic_ns() and number == 73
    assert rgb.shape == (128, 128, 3) and rgb.dtype == np.uint8
    assert np.all(rgb == [24, 56, 94])
    io._frame = (rgb, stamp - op.FRAME_NS, 74)
    with pytest.raises(TimeoutError, match="Stale"):
        io.image()


def test_startup_requires_deflect_recenter_and_confirmation():
    io = op.Operator()
    io.image = lambda: (None, 0, 1)
    events = iter([1, 0, 0])

    def draw(*_):
        motion(io, next(events))
        return "s"

    io._draw = draw
    io._check_operator()
    assert io.holding
    assert list(events) == []


@pytest.fixture
def peripherals(monkeypatch):
    """Replace both SDKs, their threads and the HighGUI window."""
    io = op.Operator()
    mouse = Mock()
    dm = NS(open=Mock(return_value=mouse), AxisConvention=NS(ROS="ros"))
    sensor = Mock()
    sensor.get_option.side_effect = op.ISP.__getitem__
    device = NS(first_depth_sensor=lambda: sensor,
                get_info={"name": "Intel D405", "serial_number": "test"}.get)
    pipeline = Mock()
    pipeline.start.return_value = NS(get_device=lambda: device)
    rs = NS(pipeline=lambda: pipeline, config=Mock(), stream=NS(color="color"),
            format=NS(rgb8="rgb8"), camera_info=NS(name="name", serial_number="serial_number"),
            option=NS(brightness="brightness", gamma="gamma"))
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    monkeypatch.setitem(sys.modules, "pyspacemouse", dm)
    monkeypatch.setitem(sys.modules, "cv2", Mock())
    monkeypatch.setenv("LUOSHI_D405_LEFT_SERIAL", "test")
    monkeypatch.setenv("DISPLAY", "test")
    monkeypatch.delenv("LUOSHI_SPACEMOUSE_PATH", raising=False)
    io._capture = io._ready.set
    io._read_hid = Mock()
    io._check_operator = Mock()
    return io, rs, dm, mouse, pipeline, sensor


def test_open_close_and_isp(peripherals):
    io, rs, dm, mouse, pipeline, sensor = peripherals
    io.open()
    rs.config.return_value.enable_device.assert_called_once_with("test")
    rs.config.return_value.enable_stream.assert_called_once_with("color", 640, 480, "rgb8", 30)
    assert sensor.set_option.call_count == 2
    assert dm.open.call_args.kwargs["axis_convention"] == "ros"
    assert io.holding
    io._check_operator.assert_called_once()
    io.close()
    io.close()
    mouse.close.assert_called_once()
    pipeline.stop.assert_called_once()


def test_isp_error_cleans_up_before_robot(peripherals):
    io, _, _, mouse, pipeline, sensor = peripherals
    sensor.get_option.side_effect = lambda _: -1
    with pytest.raises(RuntimeError, match="readback"):
        io.open()
    mouse.close.assert_called_once()
    pipeline.stop.assert_called_once()


def test_diagnostic_never_sets_camera_options(peripherals):
    io, _, _, _, _, sensor = peripherals
    io.diagnostic = True
    io.open()
    sensor.set_option.assert_not_called()
    io._check_operator.assert_not_called()
    io.close()


def test_initial_actor_and_demos_are_manual_only():
    io = op.Operator()
    io.policy_enabled = False
    io._draw = Mock(return_value="r")
    assert not io.poll(None)[0].any() and io.holding
    io._draw.return_value = " "
    io.poll(None)
    motion(io, 1)
    io._draw.return_value = ""
    assert io.poll(None)[0][0] == 1
