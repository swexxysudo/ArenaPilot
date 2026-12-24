"""Render the dashboard from real offline inference, without an emulator."""

from pathlib import Path
import sys
import subprocess
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
import imageio_ffmpeg as ff
from royalbot.ui import Window, create_app, duration
from royalbot.engine import Analyzer, Movie, DEMO, report


def main():
    out = Path(sys.argv[1])
    app = create_app()
    win = Window(autostart=False)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.resize(1160, 954)
    win.show()
    win.status.setText("Разбор записи  •  ввод отключён")
    win.edit.setEnabled(True)
    app.processEvents()
    analyzer = Analyzer(profile=None)
    movie = Movie(DEMO)
    frames = []
    process = None
    try:
        while pair := movie.read(10):
            t, fr = pair
            if t > 52.6:
                break
            sample = analyzer.process(fr, t)
            r = sample.record
            frames.append(r)
            win.progress.setValue(int(1000 * t / movie.duration))
            win.timer.setText(duration(t) + "  /  " + duration(movie.duration))
            win.detail.setChecked(14 <= t < 18 or 28 <= t < 32 or 44 <= t < 49)
            win.hist.setChecked(19 <= t < 23 or 38 <= t < 42)
            win.dash.show_result(sample)
            app.processEvents()
            img = win.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            if process is None:
                scale = f"{img.width()}x{img.height()}"
                args = [
                    ff.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-s",
                    scale,
                    "-r",
                    "10",
                    "-i",
                    "-",
                    "-an",
                    "-vcodec",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "3",
                    "-crf",
                    "17",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out),
                ]
                process = subprocess.Popen(args, stdin=subprocess.PIPE, creationflags=0x08000000)
            process.stdin.write(img.constBits())
            if r["action"] and int(t * 10) % 5 == 0:
                print(t, r["action"]["name"], r["action"]["col"], r["action"]["row"], flush=True)
            if len(frames) in [91, 101, 166, 229, 333, 360, 455, 503]:
                img.save(str(out.with_name("snap" + str(len(frames)) + ".png")))
    finally:
        if process:
            process.stdin.close()
            assert process.wait() == 0
        win.close()
        movie.close()
    report(out.with_suffix(".json"), frames)
    print(
        "frames",
        len(frames),
        "valid",
        sum(i["valid"] for i in frames),
        "timers approximated",
        sum(i["hud"].get("clock_estimated", False) for i in frames),
        "ms 50/95",
        np.percentile([i["ms"] for i in frames], [50, 95]),
    )
    print("decks", frames[-1]["deck"], frames[-1]["enemy_deck"])
    print("moves", [(e.name, round(e.t, 1)) for e in analyzer.b.history if e.team == "enemy"])


if __name__ == "__main__":
    main()
