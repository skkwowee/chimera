"""Cross-check saved probabilities, aggregation and tournament interval."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from acquire import root

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera09"))
from challenger import compare


def main():
    d = pd.read_csv(root / "predictions.csv")
    metrics = json.loads((root / "metrics.json").read_text())
    h = np.load(root / "history.npy")
    assert len(d) == len(h) == metrics["windows"]
    assert d.groupby("event").series.nunique().eq(1).all()
    preds = np.vstack(
        [
            np.column_stack(compare(h[x.index, :, ::-1], x.side.to_numpy(), x.seconds.to_numpy(), x["map"].to_numpy()))
            for _, x in d.groupby(d.index // 257)
        ]
    )
    diff = np.abs(preds - d[["neural", "blend"]].to_numpy()).max()
    assert diff < 2e-6
    gains = []
    for e, g in d.groupby("event"):
        y = g.expanded.to_numpy()
        gain = np.mean((g.neural.to_numpy() - g.blend.to_numpy()) * (g.neural.to_numpy() + g.blend.to_numpy() - 2 * y))
        gains.append(gain)
        assert abs(gain - metrics["by_event"][e]["gain"]) < 1e-12
    assert abs(np.mean(gains) - metrics["gain"]) < 1e-12
    rng = np.random.default_rng(913)
    ids = rng.integers(0, len(gains), size=(20000, len(gains)))
    means = (
        np.bincount(ids.ravel() + np.repeat(np.arange(len(ids)) * len(gains), len(gains)), minlength=ids.size).reshape(
            ids.shape
        )
        @ np.array(gains)
        / len(gains)
    )
    np.testing.assert_allclose(np.percentile(means, [2.5, 97.5]), metrics["interval"], atol=1e-12, rtol=0)
    print("Maximum probability difference after reversing player order and changing batch size:", diff)
    print("Verified", len(d), "predictions and", len(gains), "events")


if __name__ == "__main__":
    main()
