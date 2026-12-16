"""Test one-player substitutions and fixed sensitivity-based forecast adjustments."""

import numpy as np
import pandas as pd
from candidate15 import construct
from sixscene15 import update
from substitute15 import MODES
from swing15 import DEST, load_forecasts, weights


def interval(d, w, delta):
    by = pd.Series(w * delta).groupby(d.series.to_numpy()).sum().to_numpy()
    assert len(by) == 16
    lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
    return dict(gain=by.sum(), lower=lo, upper=hi, improved=(by > 0).sum())


def main():
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, truth = development()
    np.testing.assert_array_equal(y, truth[: len(d)])
    active = h[: len(d), -1, :, 5] > 0
    full = active.all(1)
    baseline = construct(m["candidate"])["both"]
    a = np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2)
    q = np.load(DEST / "substitute-altered.npy").astype(float)
    assert q.shape == (6, len(d), len(MODES), 10) and q.min() >= 0 and q.max() <= 1.00001

    def loss(x):
        return ((update(baseline, x) - np.eye(5)[y]) ** 2).sum(1)

    ref = loss(a)
    np.testing.assert_allclose(weights(d) @ ref, 0.34221059052, atol=1e-8)
    rows = []
    adjusts = []
    for j, mode in enumerate(MODES):
        alt = q[:, :, j]
        single = np.column_stack([loss(p) for p in alt.transpose(2, 0, 1)])
        shift = (a[:, :, None] - alt) * active
        effect = shift.sum(2)
        for name, mask in [("all", np.ones(len(d), bool)), ("ten", full)]:
            if name == "all" and mode == "peer":
                continue
            group = d[mask]
            w = weights(group)
            count = active[mask].sum(1)
            delta = ((single[mask] - ref[mask, None]) * active[mask]).sum(1) / count
            impact = np.abs(shift.mean(0)[mask]).sum(1) / count
            rows.append(
                dict(
                    group=name,
                    mode=mode,
                    windows=mask.sum(),
                    changes=count.sum(),
                    reference=w @ ref[mask],
                    mean_abs_change=w @ impact,
                    **interval(group, w, delta),
                )
            )
            for scale in (-0.5, 0.5):
                v = a + scale * effect
                new = loss(v.clip(0, 1))
                parts = []
                for sl in (slice(3), slice(3, None)):
                    parts.append(w @ (loss(a[sl]) - loss(v[sl].clip(0, 1)))[mask])
                adjusts.append(
                    dict(
                        group=name,
                        mode=mode,
                        scale=scale,
                        clipped=((v[:, mask] < 0) | (v[:, mask] > 1)).mean(),
                        brier=w @ new[mask],
                        first=parts[0],
                        second=parts[1],
                        **interval(group, w, (ref - new)[mask]),
                    )
                )
    for key, data in [("sensitivity", rows), ("adjust", adjusts)]:
        table = pd.DataFrame(data)
        table.to_csv(DEST / f"substitute_{key}.csv", index=False)
        print(table.sort_values("gain", ascending=False).head(10).round(7).to_string(index=False))


if __name__ == "__main__":
    main()
