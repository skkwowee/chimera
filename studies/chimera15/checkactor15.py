"""Separate who gains, whether counts change, and sensitivity to reassigning behavior."""

import sys

import numpy as np
import pandas as pd
from actor15 import MODES, check
from checkonset15 import main as players
from checktiming15 import main as team
from jointgain15 import main as joint
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def metrics(d, y, q, ref, recipe, control, mask):
    rows = []
    for task in ["signed", "change", "direction"]:
        use = mask & (y != 1) if task == "direction" else mask

        def errors(p, use=use, task=task):
            a = p[use]
            b = y[use]
            if task == "signed":
                return ((a - np.eye(3)[b]) ** 2).sum(1)
            if task == "change":
                return (1 - a[:, 1] - (b != 1)) ** 2
            return (a[:, 2] / (a[:, 0] + a[:, 2]).clip(1e-12) - (b == 2)) ** 2

        w = weights(d[use])
        before = errors(ref)
        after = errors(q)
        by = pd.Series(w * (before - after)).groupby(d.series.to_numpy()[use]).sum().to_numpy()
        assert len(by) == 16
        sample = np.random.default_rng(1515).choice(by, (20000, len(by))).sum(1)
        lo, hi = np.quantile(sample, [0.025, 0.975])
        rows.append(
            dict(
                recipe=recipe,
                control=control,
                task=task,
                windows=use.sum(),
                baseline=w @ before,
                brier=w @ after,
                gain=by.sum(),
                lower=lo,
                upper=hi,
                improved=(by > 0).sum(),
            )
        )
    return rows


def audit(test=False, prefix="actor"):
    from features14 import development

    d, y, _ = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(y)], y)
    t = targets(frame, h, r)[0][: len(y), :, 1]
    ten = (h[: len(y), -1, :, 5] > 0).all(1)
    mask = ten & (t > 0).any(1)
    assert mask.sum() == 4732 and (y[mask] < 3).all()

    def read(key):
        q = np.load(DEST / f"{key}.npy")
        assert q.shape == (3, len(y), 3) and (q >= 0).all()
        np.testing.assert_allclose(q.sum(2), 1, atol=1e-5)
        return q.mean(0)

    base = read("equal-partial-partial")
    if test:
        assert all(row["gain"] == 0 for row in metrics(d, y, base, base, "base", "base", mask))
        return
    rows = []
    for mode in MODES:
        q = read(f"{prefix}-{mode}")
        rows.extend(metrics(d, y, q, base, mode, "base", mask))
        if mode != "exchange":
            swap = read(f"{prefix}-swap-{mode}")
            # The original forward uses 512-row batches and the rotation audit uses 384.
            # Bound GPU batch rounding on the three-seed mean where the pathway is off.
            np.testing.assert_allclose(q[~ten], swap[~ten], rtol=0, atol=1e-5)
            rows.extend(metrics(d, y, q, swap, mode, "swapped", mask))
            rows.extend(metrics(d, y, q, read(f"{prefix}-exchange"), mode, "exchange", mask))
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_attribution.csv", index=False)


if __name__ == "__main__":
    check()
    audit("--test" in sys.argv)
    if "--test" not in sys.argv:
        team("actor")
        players("actor", MODES)
        joint("actor")
