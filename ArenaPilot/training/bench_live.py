"""Compare live-mode frame analysis without a device or any input dispatch."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeat", type=int, default=1, help="Reuse each frame N times with interpolated timestamps")
    parser.add_argument("--native", action="store_true", help="Use the original crop resolution")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from royalbot.engine import Analyzer, Movie, DEMO
    bot = Analyzer(profile=None)
    movie = Movie(DEMO)
    elapsed, full, aligned = [], [], []
    valid = 0
    try:
        for i in range(260):
            t, frame = movie.read(15)
            crop = frame[171:716, :244]
            raw = crop.copy() if args.native else cv2.resize(crop, (900, 1600))
            for j in range(args.repeat):
                sample = bot.process(raw, t + j / (15 * args.repeat), live=True).record
                if i < 10:
                    continue
                elapsed.append(sample["ms"])
                valid += sample["valid"]
                if sample["calibrated"]:
                    aligned.append(sample["ms"])
                if len(sample["deck"]) == 8:
                    full.append(sample["ms"])
    finally:
        movie.close()
        bot.pool.shutdown()
    print("GPU", bot.board.net.gpu, "valid", valid)
    for name, values in [("all", elapsed), ("full deck", full), ("aligned", aligned)]:
        if values:
            print(name, len(values), "p50 / p90 / p95 (ms)", np.percentile(values, [50, 90, 95]))


if __name__ == "__main__":
    main()
