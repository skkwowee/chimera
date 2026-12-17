"""Compare joint and marginal models, checking all five roster classes."""

import sys

import numpy as np
import pandas as pd
from checkhistory16 import main
from exchange16 import MODES
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def roster():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    prev, g = windows(dev, h)
    nxt = np.full(len(dev), -1)
    nxt[prev[g["linked"]]] = np.flatnonzero(g["linked"])
    size = (h[: len(dev), -1, :, 5] > 0).reshape(len(dev), 2, 5).sum(2)
    change = size > size[nxt]
    y = np.where(nxt < 0, 4, change @ np.array([1, 2]))
    rows = []
    for split in ["teams", "maps"]:
        cache = np.load(OUT / f"roster-{split}.npz")
        np.testing.assert_array_equal(y, cache["y"])
        p = cache["p"].astype(float)
        assert p.shape == (len(MODES), len(dev), 5) and p.min() >= 0
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        for sample, mask in {"all": np.ones(len(dev), bool), "quiet": g["quiet"]}.items():
            frame = dev[mask]
            w = weights(frame) if sample == "all" else np.full(len(frame), 1 / len(frame))
            loss = ((p[:, mask] - np.eye(5)[y[mask]]) ** 2).sum(-1)
            np.testing.assert_allclose(
                loss, (p[:, mask] ** 2).sum(-1) + 1 - 2 * p[:, np.flatnonzero(mask), y[mask]], atol=1e-10
            )
            for i, mode in enumerate(MODES):
                win = np.load(OUT / f"exchange-{split}-{mode}.npy").mean(0)[mask]
                stats = score(win, frame.win.to_numpy(), w)
                rec = dict(
                    split=split,
                    sample=sample,
                    mode=mode,
                    windows=len(frame),
                    win_brier=stats["brier"],
                    win_ece=stats["ece"],
                    win_auc=stats["auc"],
                )
                if mode != "direct":
                    rec.update(roster_brier=w @ loss[i], **interval(frame, w, loss[i] - loss[0]))
                rows.append(rec)
    report = pd.DataFrame(rows)
    assert len(report) == 24
    print(report[report["sample"] == "all"].round(6).to_string(index=False))
    report.to_csv(OUT / "roster.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv, "exchange", MODES)
    if "--test" not in sys.argv:
        roster()
