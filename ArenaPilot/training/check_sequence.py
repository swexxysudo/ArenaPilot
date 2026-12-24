"""Cross-check the packaged NumPy network against held-out training metrics."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from royalbot.sequence import LegacySequence as SequencePrior


def main():
    model = SequencePrior()
    archive = np.load(sys.argv[1], allow_pickle=False)
    data = archive["data"]
    assert np.array_equal(model.params["names"], archive["names"])
    test = data[(data[:,0] == 2) & (data[:,21] == 0)]
    assert len(test) == model.metrics["test"]
    cards = zones = 0
    for row in test:
        scores, depth = model.predict(row[5:11], row[11:17] / 20, row[4] / 20)
        options = row[17:21]
        cards += int(options[np.argmax(scores[options])] == row[2])
        zones += int(np.argmax(depth[row[2]]) == row[3])
    print("test", len(test), "cards", cards, "zone", zones)
    assert abs(cards / len(test) - model.metrics["top1"]) < .0001
    assert abs(zones / len(test) - model.metrics["zone"]) < .0001


if __name__ == "__main__":
    main()
