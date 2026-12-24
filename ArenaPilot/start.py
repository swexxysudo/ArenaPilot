"""Windows entry point. Unless asked to self-test, open only the replay viewer."""

import sys
import os


def main():
    if "--self-test" in sys.argv:
        os.environ["QT_QPA_PLATFORM"] = "windows" if os.name == "nt" else "offscreen"
    from royalbot.ui import Window, create_app

    app = create_app()
    if "--self-test" in sys.argv:
        from royalbot.engine import Analyzer, Movie, DEMO
        import av
        av.CodecContext.create("h264", "r")

        window = Window(autostart=False)
        bot = Analyzer(profile=None)
        if DEMO.is_file():
            v = Movie(DEMO)
            for i in range(13):
                t, fr = v.read(10)
                sample = bot.process(fr, t)
                if i==9:
                    # The Furnace has left the hand. There is no visible enemy,
                    # so the old Poison suggestion on this frame must be absent.
                    r=sample.record
                    if not r["valid"] or r["candidate"] or r["action"] or "Берегу" not in r["reason"]:
                        raise RuntimeError("Не пройдена проверка пропуска заклинания")
            v.close()
            if len(sample.record["deck"]) < 4 or not sample.record["valid"] or not sample.record["candidate"]:
                raise RuntimeError("Не пройдена проверка записи")
        else:
            import numpy as np
            sample = bot.process(np.zeros((960, 540, 3), np.uint8), 0)
            if sample.record["valid"] or sample.record["ready"]:
                raise RuntimeError("Пустой кадр принят за бой")
        if bot.board.backend != "onnx":
            raise RuntimeError(bot.board.error)
        if "--require-fast" in sys.argv and not bot.planner.model.fast:
            raise RuntimeError("Ускоренная модель INT8 недоступна")
        if "--require-fast" in sys.argv:
            from royalbot.board import _scan
            if _scan is None and os.name=="nt" and os.getenv("ARENA_PORTABLE")!="1":
                raise RuntimeError("Ускорение распознавания отметок недоступно")
            from royalbot.ui import ExperienceDialog, CardGuide
            guide=CardGuide(window)
            guide.search.setText("the-log")
            if guide.table.rowCount()!=124 or "Бревно" not in guide.info.text():
                raise RuntimeError("Не пройдена проверка справочника")
            guide.close()
            from royalbot.state import Event
            from royalbot.scouting import forecast, relative_tiles
            bot.b.history.append(Event(bot.b.elapsed-1, "enemy", "hog-rider",3.5,14.5))
            if not forecast(("hog-rider","musketeer","ice-golem")) or relative_tiles(bot.b,"cannon") is None:
                raise RuntimeError("Не пройдена проверка размещения карт и прогноза колоды")
            if DEMO.is_file() and not bot.planner.sequence.infer(bot.b):
                raise RuntimeError("Не пройдена проверка модели последовательностей")
            panel = ExperienceDialog(window, window.memory)
            panel.close()
        if "--require-gpu" in sys.argv and not all(s.gpu for s in (
            bot.board.net, bot.hand._session, bot.hud._clock._session, bot.hud._hp._session
        )):
            raise RuntimeError("DirectML недоступен")
        from PySide6.QtCore import Qt

        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.show()
        window.status.setText("Видео" if DEMO.is_file() else "Проверка экрана")
        window.dash.show_result(sample)
        app.processEvents()
        if "--preview" in sys.argv:
            target = sys.argv[sys.argv.index("--preview") + 1]
            assert window.grab().save(target)
        window.close()
        return 0
    blue = "--bluestacks" in sys.argv or os.path.basename(sys.executable).lower() in (
        "arenapilot-bluestacks.exe", "arenapilot-bluestacks-fast.exe", "arenapilot-bluestacks-fast-1.1.exe",
        "arenapilot-bluestacks-1.2.exe", "arenapilot-bluestacks-1.3.exe", "arenapilot-bluestacks-1.4.exe",
        "arenapilot-bluestacks-1.5.exe", "arenapilot-bluestacks-1.6.exe", "arenapilot-bluestacks-1.7.exe",
        "arenapilot-bluestacks-1.8.exe", "arenapilot-bluestacks-1.9.exe", "arenapilot-bluestacks-1.9.1.exe",
        "arenapilot-bluestacks-1.9.2.exe", "arenapilot-bluestacks-1.9.3.exe",
        "arenapilot-bluestacks-1.9.4.exe", "arenapilot-bluestacks-1.10.0.exe"
    )
    window = Window(autostart=not blue)
    window.show()
    if blue:
        window.bluestacks()
    return app.exec()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        import traceback

        if "--self-test" not in sys.argv:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(exc), "Arena Pilot", 0x10)
        traceback.print_exc()
        sys.exit(1)
