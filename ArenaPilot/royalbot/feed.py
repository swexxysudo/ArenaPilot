"""Low-latency video from the already selected emulator. No recording to disk."""

import shutil
import subprocess
from threading import Condition, Thread
from time import perf_counter as monotonic


class VideoFeed:
    def __init__(self, serial, width, height):
        import av
        self.size = width, height
        self.codec = av.CodecContext.create("h264", "r")
        self.codec.thread_count = 1
        self.changed = Condition()
        self.latest = None
        self.closed = False
        self.start = monotonic()
        self.process = subprocess.Popen(
            [shutil.which("adb.exe") or "adb", "-s", serial, "exec-out", "screenrecord",
             "--output-format=h264", "--size", f"{width}x{height}", "--bit-rate", "11500000",
             "--time-limit", "180", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.worker = Thread(target=self._read, daemon=True)
        self.worker.start()

    def _read(self):
        # Drain the transport independently of inference. Only the newest
        # decoded frame is retained and converted to BGR on demand.
        try:
            while not self.closed:
                data = self.process.stdout.read1(65536)
                if not data:
                    break
                stamp = monotonic()
                for packet in self.codec.parse(data):
                    for frame in self.codec.decode(packet):
                        if (frame.width, frame.height) != self.size:
                            return
                        with self.changed:
                            self.latest = stamp, frame
                            self.changed.notify()
        except Exception:
            # The consumer falls back to one-shot capture on any decoder error.
            pass
        finally:
            with self.changed:
                self.closed = True
                self.changed.notify_all()

    def read(self, after):
        with self.changed:
            self.changed.wait_for(
                lambda: self.closed or (self.latest and self.latest[0] > after), timeout=0.85
            )
            if self.closed or not self.latest or self.latest[0] <= after:
                return None
            stamp, frame = self.latest
        if monotonic() - stamp > 0.18:
            return None
        return stamp, frame.to_ndarray(format="bgr24")

    def close(self):
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=2)
        self.worker.join(timeout=1)
        self.process.stdout.close()
