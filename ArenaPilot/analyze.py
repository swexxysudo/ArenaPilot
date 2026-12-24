"""CLI for offline analysis only."""

from pathlib import Path
import argparse
import math
import numpy as np
from royalbot.engine import Analyzer, Movie, report, DEMO


def main():
    parser = argparse.ArgumentParser(description="Анализ записи боя с точки зрения нижнего игрока")
    parser.add_argument("input", nargs="?", type=Path, default=DEMO)
    parser.add_argument("-o", "--output", type=Path, default=Path("battle.json"))
    parser.add_argument("--fps", type=float, default=8.0)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Укажите путь к существующему видео боя.")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps должен быть конечным положительным числом")
    if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".json":
        parser.error("Для отчёта укажите отдельный файл .json")
    v = Movie(args.input)
    bot = None
    records = []
    try:
        bot = Analyzer(profile=None)
        while item := v.read(args.fps):
            t, img = item
            r = bot.process(img, t).record
            records.append(r)
            if len(records) % 80 == 0:
                print(f"{t:.1f} c • {r['reason']}", flush=True)
    finally:
        v.close()
        if bot is not None:
            bot.pool.shutdown()
    if not records:
        raise ValueError("Нет декодированных кадров")
    report(args.output, records)
    print(
        "deck",
        bot.b.deck,
        bot.b.locked,
        "frames",
        len(records),
        "valid",
        sum(e["valid"] for e in records),
        "action frames",
        sum(e["action"] is not None for e in records),
        "ms p50,95",
        np.percentile([e["ms"] for e in records], [50, 95]),
    )
    print("moves", [(round(a.t), a.team, a.name) for a in bot.b.history])


if __name__ == "__main__":
    main()
