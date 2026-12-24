"""Local ADB client. One explicit serial and at most one gesture per screenshot.

The application decides whether the picture actually depicts a battle. This
transport independently checks freshness, coordinates and foreground ownership.
All device operations use a named target. Nothing runs on import.
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from time import sleep
from numbers import Integral
from threading import Event, Lock
from time import perf_counter as monotonic

import cv2
import numpy as np

_SERIAL = re.compile(r"[A-Za-z0-9_\[][A-Za-z0-9_.:\[\]-]{0,191}")
_LOCAL = re.compile(r"(127\.0\.0\.1|localhost|\[::1\]):([0-9]{1,5})", re.IGNORECASE)
_GAME = re.compile(r"Window\{[0-9a-fA-F]+\s+u[0-9]+\s+com\.supercell\.clashroyale/[A-Za-z0-9._$]+\}")
_MAX_AGE = 1.15
_SWIPE_MS = 140


def _failure(stderr: bytes) -> RuntimeError:
    value = stderr.lower()
    if b"unauthorized" in value or b"authoriz" in value:
        return RuntimeError("Разрешите отладку по ADB в окне эмулятора и обновите список.")
    if b"offline" in value or b"not found" in value or b"no devices" in value:
        return RuntimeError("Эмулятор недоступен. Проверьте подключение и выберите устройство заново.")
    if b"permission" in value or b"securityexception" in value:
        return RuntimeError("Android отклонил команду. Проверьте разрешение на отладку в эмуляторе.")
    return RuntimeError("Ошибка ADB. Проверьте, что эмулятор запущен и отладка разрешена.")


def _adb_binary():
    binary = shutil.which("adb.exe" if os.name == "nt" else "adb")
    if not binary:
        raise RuntimeError(
            "ADB не найден. Добавьте Android Platform-Tools в PATH и перезапустите программу."
        )
    return binary


def _adb(*args: str, timeout: float = 4.0) -> bytes:
    binary = _adb_binary()
    try:
        result = subprocess.run(
            [binary, *args],
            check=False,
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Эмулятор не ответил вовремя. Команда автоматически не повторяется.") from exc
    except OSError as exc:
        raise RuntimeError("Не удалось запустить ADB. Проверьте установку Android Platform-Tools.") from exc
    if result.returncode:
        raise _failure(result.stderr + result.stdout[:512])
    return result.stdout


def devices() -> list[str]:
    """Return only authorized, online serials. Never select one automatically."""
    rows = _adb("devices").decode("utf-8", "replace").splitlines()
    result = []
    for line in rows:
        columns = line.split()
        if (
            len(columns) >= 2
            and columns[1] == "device"
            and _SERIAL.fullmatch(columns[0])
            and columns[0] not in result
        ):
            result.append(columns[0])
    return result


def connect(address: str) -> str:
    """Connect to a single local emulator address specified by the operator."""
    match = _LOCAL.fullmatch(address.strip()) if isinstance(address, str) else None
    if not match or not 1 <= int(match[2]) <= 65535:
        raise RuntimeError("Введите локальный адрес эмулятора с портом, например 127.0.0.1:5555.")
    host = "[::1]" if match[1] == "[::1]" else "127.0.0.1"
    serial = f"{host}:{int(match[2])}"
    output = _adb("connect", serial, timeout=6.0).decode("utf-8", "replace")
    messages = {f"connected to {serial}", f"already connected to {serial}"}
    if not any(row.strip() in messages for row in output.splitlines()):
        raise RuntimeError(
            "Нет подключения по указанному адресу. Проверьте порт и настройку ADB в эмуляторе."
        )
    return serial


def bluestacks_address(config=None) -> str:
    """Only use the local port of the user's Pie64 instance. Never edit BlueStacks."""
    if config is None:
        config = Path(os.environ.get("ProgramData", "C:/ProgramData")) / "BlueStacks_nxt/bluestacks.conf"
    try:
        source = config.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise RuntimeError("Конфигурация BlueStacks 5 недоступна. Выберите устройство через «Эмулятор».") from exc
    fields = dict(re.findall(r'(?m)^bst\.(enable_adb_access|instance\.Pie64\.(?:status\.)?adb_port)="(\d{1,5})"$', source))
    if fields.get("enable_adb_access") != "1":
        raise RuntimeError("В BlueStacks откройте «Расширенные настройки», включите Android Debug Bridge (ADB) и сохраните изменения.")
    port = int(fields.get("instance.Pie64.status.adb_port") or fields.get("instance.Pie64.adb_port", "0"))
    if not 1 <= port <= 65535:
        raise RuntimeError("Порт BlueStacks Pie64 не найден. Выберите устройство через «Эмулятор».")
    return f"127.0.0.1:{port}"


def bluestacks() -> str:
    serial = connect(bluestacks_address())
    for _ in range(12):
        if serial in devices():
            break
        sleep(0.1)
    else:
        raise RuntimeError("BlueStacks не готов. Проверьте подключение ADB и повторите попытку.")
    package = _adb("-s", serial, "shell", "pm", "path", "com.supercell.clashroyale")
    if not package.startswith(b"package:"):
        raise RuntimeError("В BlueStacks Pie64 не найдена Clash Royale.")
    return serial


def game_focused(serial: str) -> bool:
    report = _adb("-s", serial, "shell", "dumpsys", "window", timeout=1.1).decode("utf-8", "replace")
    return _focused(report)


def _focused(report):
    current = re.findall(r"(?m)^[ \t]*mCurrentFocus[ \t]*=([^\r\n]*)", report)
    return len(current) == 1 and bool(_GAME.fullmatch(current[0].strip()))


class FocusProbe:
    """Keep ADB open only for fresh, read-only window checks on one emulator."""
    def __init__(self, serial):
        if not _SERIAL.fullmatch(serial):
            raise ValueError("Неверное имя эмулятора")
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="window")
        self.proc = subprocess.Popen(
            [shutil.which("adb.exe") or "adb", "-s", serial, "shell", "-T",
             "while read token; do dumpsys window && echo AP_FOCUS_DONE || echo AP_FOCUS_FAILED; done"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _query(self):
        self.proc.stdin.write(b"check\n")
        self.proc.stdin.flush()
        data = bytearray()
        while len(data) < 1024 * 1024:
            line = self.proc.stdout.readline(65536)
            if not line or line.strip() == b"AP_FOCUS_FAILED":
                break
            if line.strip() == b"AP_FOCUS_DONE":
                return _focused(data.decode("utf-8", "replace"))
            data.extend(line)
        raise OSError("Не удалось проверить окно")

    def check(self):
        return self.worker.submit(self._query).result(timeout=.35)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.worker.shutdown()
        self.proc.wait(timeout=2)
        self.proc.stdin.close()
        self.proc.stdout.close()


def _decode(data: bytes) -> np.ndarray:
    if (
        len(data) < 45
        or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        or not data.endswith(b"IEND\xaeB\x60\x82")
    ):
        raise RuntimeError("ADB не вернул полный снимок экрана. Проверьте, что экран эмулятора включён.")
    w, h = struct.unpack_from(">II", data, 16)
    if not 0 < w <= 8192 or not 0 < h <= 8192 or w * h > 24_000_000:
        raise RuntimeError("Недопустимый размер снимка экрана.")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        raise RuntimeError("Не удалось прочитать снимок экрана эмулятора.") from exc
    if image is None or image.shape != (h, w, 3):
        raise RuntimeError("Повреждённый снимок экрана эмулятора.")
    return image


def _rgba(data: bytes) -> np.ndarray:
    if len(data) < 16:
        raise ValueError("Incomplete RGBA frame")
    w, h, fmt = struct.unpack_from("<III", data)
    offset = len(data) - 4 * w * h
    if fmt != 1 or offset not in (12, 16) or not (0 < w <= 8192 and 0 < h <= 8192 and w*h <= 24_000_000):
        raise ValueError("Unsupported Android screenshot")
    pixels = np.frombuffer(data, np.uint8, offset=offset).reshape(h, w, 4)
    return cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)


def _coords(point, width, height):
    if (
        not isinstance(point, (tuple, list))
        or len(point) != 2
        or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in point)
        or not 0 <= point[0] < width
        or not 0 <= point[1] < height
    ):
        raise RuntimeError("Координаты жеста не соответствуют последнему снимку.")
    return str(int(point[0])), str(int(point[1]))


def _fresh(when):
    if not 0 <= monotonic() - when <= _MAX_AGE:
        raise RuntimeError("Кадр устарел. Ход отменён, нужен новый снимок.")


class Emulator:
    """Use from one worker in the order capture → analyze → optional play."""

    def __init__(self, serial: str):
        if not isinstance(serial, str) or not _SERIAL.fullmatch(serial):
            raise RuntimeError("Сначала выберите подключённый эмулятор.")
        self._serial = serial
        self.use_rgba = False
        self.video = False
        self.video_retry_at = 0.0
        self.video_failures = 0
        self.video_streak = 0
        self.feed = None
        self.streamed = False
        self.probe = None
        self.probe_disabled = False
        self.last_received = 0.0
        self.after = 0.0
        self._focus_lock = Lock()
        self.background_swipe = False
        self.swipe = None
        self.swipe_started = 0.0
        self.swipe_ms = None
        self._lock = Lock()
        self._frame: tuple[float, int, int] | None = None

    @property
    def serial(self) -> str:
        return self._serial

    def _run(self, *args, timeout=4.0):
        return _adb("-s", self._serial, *args, timeout=timeout)

    def close_feed(self):
        feed, self.feed = self.feed, None
        self._frame = None
        if feed:
            feed.close()

    def prepare_focus(self):
        if self.probe is None and not self.probe_disabled:
            try:
                self.probe = FocusProbe(self.serial)
            except OSError:
                self.probe_disabled = True

    def close_focus(self):
        if self.probe:
            self.probe.close()
            self.probe = None

    def _check_focus(self):
        # A periodic check and a gesture can share the pipe, never the answer.
        with self._focus_lock:
            if self.probe:
                try:
                    return self.probe.check()
                except (TimeoutError, OSError):
                    self.close_focus()
                    self.probe_disabled = True
        return game_focused(self._serial)

    def _retry_video(self, now):
        # A busy encoder or an idle display can interrupt screenrecord.
        # Keep the user's mode and throttle retries if the codec is unavailable.
        self.video_streak = 0
        self.video_failures = min(6, self.video_failures + 1)
        self.video_retry_at = now + (0, 0, 1, 2, 4, 8, 15)[self.video_failures]

    def check_swipe(self, *, closing=False):
        """Only the wait for ADB runs in parallel. No queued or repeated gestures."""
        proc = self.swipe
        if proc is None:
            return True
        elapsed = monotonic() - self.swipe_started
        if proc.poll() is None and not closing and elapsed < 1.5:
            return False
        self.swipe = None
        try:
            out, err = proc.communicate(timeout=max(0.01, 1.5 - elapsed))
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.communicate()
            raise RuntimeError("Эмулятор не ответил вовремя. Команда не повторяется.") from exc
        self.swipe_ms = round(1000 * (monotonic() - self.swipe_started), 1)
        if proc.returncode or out.strip():
            raise _failure(err + out[:512])
        return True

    def capture(self) -> np.ndarray:
        """Return full-resolution BGR, without any scaling or cropping."""
        with self._lock:
            self._frame = None
            self.swipe_ms = None
            self.check_swipe()
            start = monotonic()
            self.streamed = False
            if self.feed:
                # Restart before Android's 180 s limit. A new full-resolution
                # still establishes the physical coordinate space each time.
                if start - self.feed.start < 174:
                    # A frame may already have arrived during inference. Never
                    # reuse it twice or consume a frame from before activation.
                    cutoff = max(self.after, self.last_received, start - 0.018)
                    item = self.feed.read(cutoff)
                    if item is not None:
                        stamp, image = item
                        self.video_streak += 1
                        if self.video_streak >= 10:
                            self.video_failures = 0
                        self.last_received = stamp
                        h, w = image.shape[:2]
                        self._frame = (stamp, w, h)
                        self.streamed = True
                        return image
                    self._retry_video(monotonic())
                self.close_feed()
                start = monotonic()
            if self.use_rgba:
                try:
                    image = _rgba(self._run("exec-out", "screencap"))
                except ValueError:
                    self.use_rgba = False
            if not self.use_rgba:
                image = _decode(self._run("exec-out", "screencap", "-p"))
            h, w = image.shape[:2]
            if self.video and w < h and start >= self.video_retry_at:
                try:
                    from .feed import VideoFeed
                    self.feed = VideoFeed(self.serial, w, h)
                except Exception:
                    self._retry_video(monotonic())
            self._frame = (start, w, h)
            return image

    def play(self, start: tuple[int, int], target: tuple[int, int], stop: Event, *, max_age=None) -> bool:
        """Consume the frame once. Return False if cancelled before dispatch.

        Never retry input, even on timeout. A gesture that has already reached
        Android cannot be withdrawn. A successful command is not evidence that
        a card was played — the caller checks subsequent frames for that.
        """
        with self._lock:
            frame, self._frame = self._frame, None
            if not isinstance(stop, Event):
                raise RuntimeError("Для ввода нужен сигнал остановки.")  # noqa: TRY004
            if stop.is_set() or not self.check_swipe():
                return False
            if frame is None:
                raise RuntimeError("Для каждого хода нужен новый снимок экрана.")
            when, width, height = frame
            source = _coords(start, width, height)
            destination = _coords(target, width, height)
            if source == destination:
                raise RuntimeError("Начало и конец жеста совпадают.")
            if max_age is not None and monotonic() - when > max_age:
                return False
            _fresh(when)
            # Only the actual focused window is authoritative. The last activity
            # can still be Clash Royale under the lock screen or an Android dialog.
            focused = self._check_focus()
            if stop.is_set():
                return False
            if not focused:
                raise RuntimeError("Clash Royale не в фокусе или открыто другое окно. Ввод отменён.")
            _fresh(when)
            if stop.is_set():
                return False
            if self.streamed and monotonic() - when > 0.30:
                return False
            if max_age is not None and monotonic() - when > max_age:
                return False
            # Keep at least three 60 Hz updates for the drag. No retry if a
            # slow emulator misses it. The longer setting remains available.
            duration = (75 if os.getenv("ARENA_LONG_DRAG")=="1" else 50) if self.streamed else _SWIPE_MS
            args = ("shell", "input", "swipe", *source, *destination, str(duration))
            if self.background_swipe:
                binary = _adb_binary()
                self.swipe_started = monotonic()
                if stop.is_set() or (self.streamed and self.swipe_started - when > .30):
                    return False
                if max_age is not None and self.swipe_started - when > max_age:
                    return False
                _fresh(when)
                self.swipe = subprocess.Popen(
                    [binary, "-s", self.serial, *args], stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return True
            output = self._run(*args, timeout=1.5)
            if output.strip():
                raise _failure(output)
            return True
