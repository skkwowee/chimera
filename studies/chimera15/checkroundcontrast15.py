"""Compare fixed winner forecasts and within-half rankings using development data."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from quietgate15 import gate
from roundcontrast15 import MODES, SEEDS, partners
from swing15 import DEST, load_forecasts, weights


def main(transfer, test, cross=False):
    from features14 import development

    d, h, _, _ = development()
    dev, _, models = load_forecasts()
    n = len(dev)
    y = dev.win.to_numpy()
    full = (h[:n, -1, :, 5] > 0).all(1)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    pairs = partners(d, h)[:, :n]
    assert (pairs < n).all()
    valid = y[pairs] != y[None, :]
    assert full[valid.any(0)].all()
    prefix = ("crossround" if cross else "roundcontrast") + ("maps" if transfer else "")
    base = models["candidate"]["win"][:, 1]
    predictions = {"candidate": base}
    for mode in MODES:
        raw = np.tile(base, (len(SEEDS), 1)) if test else np.load(DEST / f"{prefix}-{mode}.npy")
        assert raw.shape == (len(SEEDS), n) and raw.min() >= 0 and raw.max() <= 1
        predictions[mode] = raw.mean(0)
        predictions[mode + "25"] = base * 0.75 + predictions[mode] * 0.25
    rows = []
    for task, keep in [("all", np.ones(n, bool)), ("full", full), ("quiet", quiet), ("rank", valid.any(0))]:
        if cross and task == "rank":
            continue
        sample = dev[keep]
        w = weights(sample)
        values = {}
        for key, p in predictions.items():
            if task == "rank":
                sign = np.sign((p[None, :] - p[pairs]) * (y[None, :] - y[pairs]))
                values[key] = (((sign + 1) / 2) * valid).sum(0)[keep] / valid.sum(0)[keep]
            else:
                values[key] = (p[keep] - y[keep]) ** 2
        for ctrl, key in [("candidate", k) for k in predictions if k != "candidate"] + [
            (mode + suffix, "paired" + suffix) for mode in MODES[1:] for suffix in ("", "25")
        ]:
            a, b = values[ctrl], values[key]
            rows.append(
                dict(
                    task=task,
                    windows=keep.sum(),
                    control=ctrl,
                    recipe=key,
                    reference=w @ a,
                    score=w @ b,
                    **interval(sample, w, b - a if task == "rank" else a - b),
                )
            )
    table = pd.DataFrame(rows)
    if test:
        print(table.groupby("task").gain.max())
        np.testing.assert_allclose(table.gain, 0, atol=1e-7)
        print(table.groupby("task").windows.first())
    else:
        print(table[table.recipe == "paired"].round(6).to_string(index=False))
        table.to_csv(DEST / f"{prefix}_winner.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv, "--test" in sys.argv, "--cross" in sys.argv)
