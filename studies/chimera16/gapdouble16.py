"""Average conditional second-kill probabilities over all possible openers.

The outcome is no strict same-killer double, T double or CT double.
All held windows enter the score, including windows without a death.
Scores use equal snapshots and resample series with predictions fixed.
The fixed six percent is a descriptive pooled-rate sensitivity only.
"""

import numpy as np
import pandas as pd
from gapcascade16 import opening
from history16 import OUT, development, load_forecasts


def setup(d, idx):
    g = pd.factorize(d.series.iloc[idx])[0]
    m = g.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
    den = boot @ np.bincount(g)

    def diff(v):
        total = np.bincount(g, v)
        lo, hi = np.quantile(boot @ total / den, [0.025, 0.975])
        return dict(gain=v.mean(), low=lo, high=hi, improved=(total > 0).sum())

    return diff


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    killer, _, double = opening(h)
    rows = []
    for split in ("teams", "maps", "extra"):
        with (
            np.load(OUT / f"gapopener-{split}-local.npz") as first,
            np.load(OUT / f"gapcascade-{split}-local.npz") as second,
        ):
            for k in ("r", "i", "j"):
                np.testing.assert_array_equal(first[k], second[k])
            idx, start = np.unique(first["r"], return_index=True)
            np.testing.assert_array_equal(idx, np.arange(n, len(d)) if split == "extra" else np.arange(n))
            pred = {}
            for k in ("base", "angle", "forward", "wrong_angle", "wrong", "reverse", "constant", "normalized"):
                if k == "constant":
                    conditional = 0.06 * (second["base"] > 0)
                else:
                    conditional = second["angle" if k == "normalized" else k]
                p = first["normalized" if k == "normalized" else "first"]
                mass = np.add.reduceat(p * conditional, start, axis=0)
                pred[k] = np.c_[1 - mass.sum(1), mass]
                assert np.isfinite(pred[k]).all() and (pred[k] >= 0).all()
        target = double[idx] * (1 + killer[idx] // 5)
        y = np.eye(3)[target]
        diff = setup(d, idx)
        loss = {k: ((v - y) ** 2).sum(1) for k, v in pred.items()}
        for k, v in pred.items():
            prob = 1 - v[:, 0]
            call = prob >= 0.05
            for ctrl in ("base", "constant", "wrong_angle", "angle"):
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        control=ctrl,
                        windows=len(idx),
                        doubles=double[idx].sum(),
                        forecast=prob.mean(),
                        rate=double[idx].mean(),
                        brier=loss[k].mean(),
                        **diff(loss[ctrl] - loss[k]),
                        calls=call.sum(),
                        correct=(double[idx] & call).sum(),
                        mean_call=prob[call].mean() if call.any() else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapdouble.csv", index=False)
    print(
        table.query("control=='base' and model in ['constant','angle','forward','wrong_angle']")
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
