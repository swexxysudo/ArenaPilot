"""Exercise the transport without contacting any emulator or starting adb."""

import subprocess
from threading import Event
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from royalbot import android

SERIAL = "emulator-5554"
FOCUS = b"  mCurrentFocus=Window{f31e41 u0 com.supercell.clashroyale/com.supercell.titan.GameApp}\r\n"
IMAGE = np.full((960, 540, 3), [222, 130, 9], np.uint8)
PNG = cv2.imencode(".png", IMAGE)[1].tobytes()
SOURCE = (198, 870)
TARGET = (503, 420)


@pytest.fixture(autouse=True)
def prevent_adb(monkeypatch):
    deny = Mock(side_effect=AssertionError("real ADB disabled"))
    monkeypatch.setattr(android.subprocess, "run", deny)
    monkeypatch.setattr(android.shutil, "which", lambda binary: "test-adb.exe")


@pytest.fixture()
def fake(monkeypatch):
    runner = Mock(side_effect=[PNG, FOCUS, b""])
    monkeypatch.setattr(android, "_adb", runner)
    return runner


def test_list_filters_unauthorized_and_offline(fake):
    fake.side_effect = [
        (
            b"List of devices attached\r\n"
            b"emulator-5554\tdevice\r\n"
            b"127.0.0.1:7777\toffline\r\n"
            b"ABC\tunauthorized\r\n"
            b"XYZ\trecovery\r\n"
            b"127.0.0.1:3333\tdevice\r\n"
            b"emulator-5554\tdevice\r\n"
        )
    ]
    assert android.devices() == ["emulator-5554", "127.0.0.1:3333"]
    fake.assert_called_once_with("devices")


def test_pie_local_port(tmp_path, fake, monkeypatch):
    d = tmp_path / "BlueStacks_nxt"
    d.mkdir()
    monkeypatch.setenv("ProgramData", str(tmp_path))
    c = d / "bluestacks.conf"
    c.write_text('bst.enable_adb_access="1"\nbst.instance.Pie64.adb_port="5555"\n'
                 'bst.instance.Pie64.status.adb_port="5595"\nbst.instance.Pie64_1.status.adb_port="5585"\n')
    fake.side_effect = [b"connected to 127.0.0.1:5595\n", b"127.0.0.1:5595\tdevice\n",
                        b"package:/data/app/game/base.apk\n", FOCUS]
    serial = android.bluestacks()
    assert serial == "127.0.0.1:5595" and android.game_focused(serial)
    assert fake.call_args_list[2].args == ("-s", serial, "shell", "pm", "path", "com.supercell.clashroyale")


@pytest.mark.parametrize("enabled, port", [(0, "5555"), (1, "65536"), (1, "0"), (1, "localhost:5555")])
def test_pie_unavailable(tmp_path, fake, enabled, port):
    c = tmp_path / "bluestacks.conf"
    c.write_text(f'bst.enable_adb_access="{enabled}"\nbst.instance.Pie64.status.adb_port="{port}"\n')
    with pytest.raises(RuntimeError):
        android.bluestacks_address(c)
    fake.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "0.0.0.0:5555",
        "127.0.0.1",
        "localhost:0",
        "5555",
        "localhost:70000",
        "::1",
        "127.0.0.1:5555;reboot",
        "192.168.0.1:5555",
        "localhost.com:80",
        None,
    ],
)
def test_reject_nonlocal_or_ambiguous_endpoint(fake, bad):
    with pytest.raises(RuntimeError):
        android.connect(bad)
    fake.assert_not_called()


def test_connect_with_loopback(fake):
    fake.side_effect = [
        b"connected to 127.0.0.1:5555\r\n",
        b"already connected to [::1]:5555\n",
        b"failed to connect to 127.0.0.1:7777\n",
    ]
    assert android.connect("localhost:5555") == "127.0.0.1:5555"
    assert android.connect("[::1]:5555") == "[::1]:5555"
    with pytest.raises(RuntimeError):
        android.connect("127.0.0.1:7777")
    assert all(c.args[0] == "connect" for c in fake.call_args_list)


@pytest.mark.parametrize("bad", ["", " ", None, "-d", "host; reboot", "a b"])
def test_explicit_target_required(fake, bad):
    with pytest.raises(RuntimeError):
        android.Emulator(bad)
    fake.assert_not_called()


def test_one_exact_swipe_per_frame(fake):
    dev = android.Emulator(SERIAL)
    assert dev.serial == SERIAL
    with pytest.raises(RuntimeError, match="новый снимок"):
        dev.play(SOURCE, TARGET, Event())
    frame = dev.capture()
    np.testing.assert_array_equal(frame, IMAGE)
    assert dev.play(SOURCE, TARGET, Event())
    with pytest.raises(RuntimeError, match="новый снимок"):
        dev.play(SOURCE, TARGET, Event())
    assert [c.args for c in fake.call_args_list] == [
        ("-s", SERIAL, "exec-out", "screencap", "-p"),
        ("-s", SERIAL, "shell", "dumpsys", "window"),
        ("-s", SERIAL, "shell", "input", "swipe", "198", "870", "503", "420", "140"),
    ]


@pytest.mark.parametrize("long_drag,duration",[("0","50"),("1","75")])
def test_stream_swipe_checks_focus_and_uses_shorter_duration(fake,monkeypatch,long_drag,duration):
    monkeypatch.setenv("ARENA_LONG_DRAG",long_drag)
    dev = android.Emulator(SERIAL)
    feed = dev.feed = Mock(start=android.monotonic())
    feed.read.side_effect = lambda t: (android.monotonic(), IMAGE)
    fake.side_effect = [FOCUS, b""]
    assert dev.capture() is IMAGE and dev.streamed
    assert dev.play(SOURCE, TARGET, Event())
    assert fake.call_args_list[0].args[-3:] == ("shell", "dumpsys", "window")
    assert fake.call_args_list[1].args[-1] == duration
    with pytest.raises(RuntimeError, match="новый снимок"):
        dev.play(SOURCE, TARGET, Event())


def test_feed_uses_native_dimensions_and_invalidates_on_close(fake):
    dev = android.Emulator(SERIAL)
    feed = dev.feed = Mock(start=android.monotonic())
    feed.read.side_effect = lambda t: (t + .001, IMAGE)
    assert dev.capture() is IMAGE and dev.streamed
    dev.close_feed()
    feed.close.assert_called_once()
    with pytest.raises(RuntimeError, match="новый снимок"):
        dev.play(SOURCE, TARGET, Event())
    fake.assert_not_called()


def test_repeated_checks_read_new_focus_and_reject_mixed_windows(monkeypatch):
    import io
    process = Mock()
    process.stdin = io.BytesIO()
    end = b"AP_FOCUS_DONE\r\n"
    process.stdout = io.BytesIO(FOCUS + end + FOCUS + FOCUS + end + b"mCurrentFocus=null\n" + end)
    monkeypatch.setattr(android.subprocess, "Popen", Mock(return_value=process))
    probe = android.FocusProbe(SERIAL)
    try:
        assert probe.check() and not probe.check() and not probe.check()
        assert process.stdin.getvalue() == b"check\n"*3
        with pytest.raises(OSError):
            probe.check()
    finally:
        probe.close()


def test_reader_failure_falls_back_to_new_check_and_no_swipe(fake):
    dev = android.Emulator(SERIAL)
    dev.probe = Mock()
    dev.probe.check.side_effect = TimeoutError()
    fake.side_effect = [PNG, b"mCurrentFocus=null\n"]
    dev.capture()
    with pytest.raises(RuntimeError, match="фокусе"):
        dev.play(SOURCE, TARGET, Event())
    assert dev.probe is None and dev.probe_disabled
    assert len(fake.call_args_list) == 2


def test_stalled_video_falls_back_to_new_snapshot_and_recovers(fake, monkeypatch):
    from royalbot import feed as video
    recovered = Mock(start=android.monotonic())
    recovered.read.side_effect = lambda t: (android.monotonic(), IMAGE)
    factory = Mock(return_value=recovered)
    monkeypatch.setattr(video, "VideoFeed", factory)
    dev = android.Emulator(SERIAL)
    dev.video = True
    feed = dev.feed = Mock(start=android.monotonic())
    feed.read.return_value = None
    np.testing.assert_array_equal(dev.capture(), IMAGE)
    assert not dev.streamed and dev.video
    feed.close.assert_called_once()
    factory.assert_called_once_with(SERIAL, 540, 960)
    assert dev.capture() is IMAGE and dev.streamed
    assert fake.call_count == 1


def test_chronic_video_failure_backs_off_and_recovers(fake, monkeypatch):
    from royalbot import feed as video
    clock = Mock(return_value=10.)
    monkeypatch.setattr(android, "monotonic", clock)
    fake.side_effect = [PNG] * 4
    live = Mock(start=11.)
    live.read.side_effect = lambda t: (t+.001, IMAGE)
    factory = Mock(side_effect=[OSError(), OSError(), live])
    monkeypatch.setattr(video, "VideoFeed", factory)
    dev = android.Emulator(SERIAL)
    dev.video = True
    for _ in range(3):
        dev.capture()
    assert dev.video and not dev.streamed and factory.call_count == 2
    clock.return_value = 11.1
    dev.capture()
    for _ in range(10):
        assert dev.capture() is IMAGE and dev.streamed
    assert not dev.video_failures and factory.call_count == 3


def test_stream_cannot_reuse_old_frame_or_sample_before_activation(monkeypatch, fake):
    dev = android.Emulator(SERIAL)
    feed = dev.feed = Mock(start=10.)
    dev.after = 10.1
    monkeypatch.setattr(android, "monotonic", Mock(side_effect=[10.11, 10.12, 10.15]))
    feed.read.side_effect = [(10.108, IMAGE), (10.115, IMAGE), (10.149, IMAGE)]
    for _ in range(3):
        assert dev.capture() is IMAGE
    assert [c.args[0] for c in feed.read.call_args_list] == pytest.approx([10.1, 10.108, 10.132])
    fake.assert_not_called()


def test_stream_drops_late_input_after_focus_check(monkeypatch, fake):
    dev = android.Emulator(SERIAL)
    feed = dev.feed = Mock(start=10.)
    feed.read.return_value = (10.1, IMAGE)
    monkeypatch.setattr(android, "monotonic", Mock(side_effect=[10.11, 10.12, 10.45, 10.451]))
    fake.side_effect = [FOCUS]
    dev.capture()
    assert dev.play(SOURCE, TARGET, Event()) is False
    assert fake.call_count == 1


@pytest.mark.parametrize("header", [12,16])
def test_blue_rgba_and_fallback(fake, header):
    import struct
    raw = struct.pack("<IIII",540,960,1,0)[:header] + cv2.cvtColor(IMAGE, cv2.COLOR_BGR2RGBA).tobytes()
    fake.side_effect = [raw, raw[:-1], PNG]
    device = android.Emulator(SERIAL)
    device.use_rgba = True
    np.testing.assert_array_equal(device.capture(), IMAGE)
    assert device.use_rgba
    np.testing.assert_array_equal(device.capture(), IMAGE)
    assert not device.use_rgba
    assert [c.args[-1] for c in fake.call_args_list] == ["screencap","screencap","-p"]


@pytest.mark.parametrize(
    "pos", [(-1, 0), (0, 960), (540, 0), (True, 10), (4.1, 4), (0,), ("1", "2"), SOURCE]
)
def test_bounds(fake, pos):
    dev = android.Emulator(SERIAL)
    dev.capture()
    with pytest.raises(RuntimeError):
        dev.play(SOURCE, pos, Event())
    assert fake.call_count == 1


@pytest.mark.parametrize(
    "report",
    [
        b"mCurrentFocus=null\n",
        b"mFocusedApp=ActivityRecord{abc u0 com.supercell.clashroyale/.MainActivity}\n",
        b"mCurrentFocus=Window{abc u0 com.supercell.clashroyale.other/.MainActivity}",
        b"mCurrentFocus=Window{abc u0 other.com.supercell.clashroyale/.MainActivity}",
        b"mCurrentFocus=Window{abc u0 another.app/.Activity com.supercell.clashroyale/.Fake}",
        FOCUS + b"mCurrentFocus=Window{abc u0 com.android.settings/.Dashboard}",
        (
            b"mCurrentFocus=Window{abc u0 com.android.systemui/.Dialog}\n"
            b"mLastFocus=Window{abc u0 com.supercell.clashroyale/.MainActivity}"
        ),
    ],
)
def test_reject_unverified_focus(fake, report):
    fake.side_effect = [PNG, report]
    dev = android.Emulator(SERIAL)
    dev.capture()
    with pytest.raises(RuntimeError, match="фокусе"):
        dev.play(SOURCE, TARGET, Event())
    assert fake.call_count == 2


def test_broken_capture_invalidates_previous_frame(fake):
    fake.side_effect = [PNG, PNG[:-5]]
    dev = android.Emulator(SERIAL)
    dev.capture()
    with pytest.raises(RuntimeError, match="снимок"):
        dev.capture()
    with pytest.raises(RuntimeError, match="новый снимок"):
        dev.play(SOURCE, TARGET, Event())
    assert fake.call_count == 2


@pytest.mark.parametrize("clock,count", [([0.0, 1.4], 1), ([0.0, 0.05, 1.4], 2)])
def test_stale_before_or_after_focus(monkeypatch, fake, clock, count):
    monkeypatch.setattr(android, "monotonic", Mock(side_effect=clock))
    dev = android.Emulator(SERIAL)
    dev.capture()
    with pytest.raises(RuntimeError, match="устарел"):
        dev.play(SOURCE, TARGET, Event())
    assert fake.call_count == count


@pytest.mark.parametrize("before", [True, False])
def test_stop_prevents_swipe(fake, before):
    stop = Event()

    def run(*args, **kwargs):
        if "screencap" in args:
            return PNG
        assert "dumpsys" in args
        stop.set()
        return FOCUS

    fake.side_effect = run
    dev = android.Emulator(SERIAL)
    dev.capture()
    if before:
        stop.set()
    assert dev.play(SOURCE, TARGET, stop) is False
    assert fake.call_count == (1 if before else 2)


def test_failed_swipe_not_reissued(fake):
    fake.side_effect = [PNG, FOCUS, b"SecurityException"]
    dev = android.Emulator(SERIAL)
    dev.capture()
    with pytest.raises(RuntimeError, match="отклонил"):
        dev.play(SOURCE, TARGET, Event())
    with pytest.raises(RuntimeError, match="новый снимок"):
        dev.play(SOURCE, TARGET, Event())
    assert fake.call_count == 3


@pytest.mark.parametrize("outcome", ["ok", "timeout", "error"])
def test_background_swipe_allows_capture_but_never_overlaps(fake, monkeypatch, outcome):
    child = Mock(returncode=0)
    child.poll.return_value = None
    spawn = Mock(return_value=child)
    monkeypatch.setattr(android.subprocess, "Popen", spawn)
    dev = android.Emulator(SERIAL)
    dev.background_swipe = True
    dev.feed = Mock(start=android.monotonic())
    dev.feed.read.side_effect = lambda t: (android.monotonic(), IMAGE)
    fake.side_effect = [FOCUS]
    dev.capture()
    assert dev.play(SOURCE, TARGET, Event())
    assert dev.capture() is IMAGE
    assert not dev.play(SOURCE, TARGET, Event())
    child.communicate.assert_not_called()
    if outcome == "timeout":
        dev.swipe_started -= 2
        child.communicate.side_effect = [subprocess.TimeoutExpired("adb", 1.5), (b"", b"")]
        with pytest.raises(RuntimeError, match="вовремя"):
            dev.capture()
        child.kill.assert_called_once()
    elif outcome == "error":
        child.poll.return_value = child.returncode = 1
        child.communicate.return_value = b"", b"SecurityException"
        with pytest.raises(RuntimeError, match="отклонил"):
            dev.capture()
    else:
        child.poll.return_value = 0
        child.communicate.return_value = b"", b""
        assert dev.capture() is IMAGE and dev.swipe_ms is not None
    assert dev.swipe is None
    assert spawn.call_count == fake.call_count == 1
    assert spawn.call_args.args[0][1:] == ["-s", SERIAL, "shell", "input", "swipe", "198", "870", "503", "420", "50"]


def test_subprocess_arguments_and_failure_messages(monkeypatch):
    proc = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, b"device123\tdevice", b""),
            subprocess.CompletedProcess([], 1, b"", b"error: device unauthorized"),
            subprocess.TimeoutExpired("test-adb", 1),
            OSError(),
        ]
    )
    monkeypatch.setattr(android.subprocess, "run", proc)
    assert android.devices() == ["device123"]
    assert proc.call_args.args[0] == ["test-adb.exe", "devices"]
    assert proc.call_args.kwargs["shell"] is False
    assert proc.call_args.kwargs["timeout"] > 0
    for msg in ("Разрешите", "вовремя", "запустить"):
        with pytest.raises(RuntimeError, match=msg):
            android.devices()
    monkeypatch.setattr(android.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="не найден"):
        android.devices()
