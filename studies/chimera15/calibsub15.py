"""Diagnostic calibration controls for exploratory one-player sensitivity adjustments."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from sixscene15 import update
from substitute15 import MODES
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, _ = development()
    live = h[: len(d), -1, :, 5] > 0
    full = live.all(1)
    base = construct(m["candidate"])["both"]
    a = np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2)
    q = np.load(DEST / "substitute-altered.npy").astype(float)

    def shift(mode):
        return (0.5 * ((a[:, :, None] - q[:, :, MODES.index(mode)]) * live).sum(2) + a).clip(0, 1) - a

    def score(v):
        return ((update(base, v) - np.eye(5)[y]) ** 2).sum(1)

    ref = score(a)
    rows = []
    for mode, offset in [
        ("reverse", shift("reverse")),
        ("routes", shift("routes")),
        ("split", np.where(full, shift("reverse"), shift("routes"))),
    ]:
        delta = offset.mean(0)
        actual = score(a + offset)
        for group, mask in [("all", np.ones(len(d), bool)), ("ten", full), ("reduced", ~full)]:
            subset = d[mask]
            w = weights(subset)
            global_w = weights(d)[mask]
            keys = pd.DataFrame(
                dict(series=subset.series.to_numpy(), count=live[mask].sum(1), bin=(a.mean(0)[mask] * 10).astype(int))
            )
            for name, cols in [("original", []), ("roster", ["count"]), ("matched", ["series", "count", "bin"])]:
                expected = np.zeros(len(d))
                if cols:
                    temp = (
                        keys.assign(weight=w, mass=w * delta[mask]).groupby(cols)[["weight", "mass"]].transform("sum")
                    )
                    expected[mask] = (temp.mass / temp.weight).to_numpy()
                    np.testing.assert_allclose(w @ expected[mask], w @ delta[mask], atol=1e-9)
                ctrl = score((a.mean(0) + expected).clip(0, 1)[None])
                if not cols:
                    np.testing.assert_allclose(ctrl, ref, atol=1e-8)
                rows.append(
                    dict(
                        mode=mode,
                        group=group,
                        control=name,
                        global_mass=global_w.sum(),
                        global_gain=global_w @ (ctrl - actual)[mask],
                        mean_shift=w @ delta[mask],
                        brier=w @ actual[mask],
                        reference=w @ ctrl[mask],
                        **interval(subset, w, (ctrl - actual)[mask]),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.control != "roster"].round(6).to_string(index=False))
    table.to_csv(DEST / "substitute_calibration.csv", index=False)


if __name__ == "__main__":
    main()
