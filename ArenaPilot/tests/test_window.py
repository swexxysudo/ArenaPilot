"""Smoke-test the real worker, local replay, controls and teardown on Windows."""

import os
import time
import pytest

if os.name != "nt":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from royalbot.ui import Window, create_app
from royalbot.engine import DEMO


def test_live_queue_keeps_only_last_image_and_preserves_records():
    from types import SimpleNamespace
    from royalbot.ui import Stream
    app = create_app()
    stream = Stream(blue=True)
    signals = []
    stream.frame.connect(lambda image, duration: signals.append(image))
    for i in range(100):
        stream.publish_live(SimpleNamespace(record=i))
    app.processEvents()
    assert signals == [None]
    latest, records = stream.take_live()
    assert latest.record == 99 and list(records) == list(range(99))
    stream.publish_live(SimpleNamespace(record=100))
    app.processEvents()
    assert signals == [None, None]


def test_clean_checkout_and_panel_selection(tmp_path, monkeypatch):
    from royalbot import ui
    monkeypatch.setattr(ui, "DEMO", tmp_path / "missing.mp4")
    app = create_app()
    win = Window()
    try:
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        win.show()
        app.processEvents()
        assert win.stream is None and not win.export.isEnabled() and win.pause.isHidden()
        assert win.decks.isChecked() and not win.auto.isVisible()
        for panel in (win.hist, win.detail, win.decks):
            panel.click()
            assert win.tabs.checkedButton() is panel
            assert win.dash.more == (panel is win.hist)
            assert win.dash.details == (panel is win.detail)
        assert not win.grab().isNull()
    finally:
        win.close()


@pytest.mark.skipif(not DEMO.is_file(), reason="Optional local replay")
def test_window_offline(monkeypatch):
    from royalbot import android

    calls = []

    def unexpected(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Offline playback must not contact ADB")

    monkeypatch.setattr(android, "_adb", unexpected)
    app = create_app()
    win = Window(autostart=False)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.show()

    def until(check):
        deadline = time.monotonic() + 12
        while not check() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.015)
        assert check()

    try:
        win.video(DEMO)
        until(lambda: len(win.records) >= 4)
        assert not win.live and not win.auto.isVisible()
        win.toggle()
        assert win.stream.pause
        win.progress.setValue(510)
        win.seek()
        until(lambda: win.records and win.records[-1]["t"] >= 26)
        assert not win.grab().isNull()
        win.hist.setChecked(True)
        win.detail.setChecked(True)
        assert win.dash.details and not win.dash.more
        win.toggle()
        until(lambda: len(win.records) > 4)
        win.halt()
        until(lambda: not win.stream.isRunning())
        assert not calls
    finally:
        win.close()
        app.processEvents()
    assert win.stream is None


def test_pie_observer_waits_for_game(monkeypatch):
    from royalbot import android
    import numpy as np
    from threading import Event

    shown = Event()
    captures = []
    def capture(device):
        captures.append(device.serial)
        return np.zeros((1600, 900, 3), np.uint8)
    monkeypatch.setattr(android, "bluestacks", lambda: "127.0.0.1:5555")
    monkeypatch.setattr(android, "game_focused", lambda serial: shown.is_set())
    monkeypatch.setattr(android.Emulator, "prepare_focus", lambda device: None)
    monkeypatch.setattr(android.Emulator, "capture", capture)
    app = create_app()
    win = Window(autostart=False)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.show()

    def until(check):
        deadline = time.monotonic() + 10
        while not check() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.015)
        assert check()
    try:
        win.bluestacks()
        until(lambda: win.status.text().startswith("Откройте Clash Royale"))
        assert not captures and not win.auto.isEnabled()
        shown.set()
        until(lambda: win.dash.display_ms is not None and "Окно" in win.live_label.text())
        assert any(r.get("display_ms", -1) >= 0 for r in win.records)
        assert win.stream.disarmed.is_set() and not win.auto.isEnabled()
        assert set(captures) == {"127.0.0.1:5555"}
        shown.clear()
        until(lambda: win.dash.snapshot is None)
        assert win.dash.display_ms is None and not win.auto.isEnabled()
        assert not any(r["sent"] for r in win.records)
    finally:
        win.close()
        app.processEvents()
