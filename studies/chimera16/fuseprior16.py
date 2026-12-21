"""Honest offsets for postplant updates.

For each outer group, train plant models on two of three training-series
blocks and score the third. Never train an updater on a prediction fitted
using the outer test pool. Refit on the full outer training group for the
test prior and assert exact agreement with the initial replay forecast.
"""

import numpy as np
import pandas as pd
from fuserisk16 import counts, inputs, sets
from fusevalue16 import frame, value
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary
from sklearn.model_selection import GroupKFold


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, live, base, first, _, change = frame()
    pos, _, _, players, _ = inputs()
    np.testing.assert_array_equal(r, pos)
    y = 1 - d.win.to_numpy()[r]
    series = d.series.to_numpy()[r]
    labels = (first > 0) & (first <= 320)
    pair = labels.reshape(-1, 2, 5).sum(2)
    branch = pair[:, 0] * 6 + pair[:, 1]
    z = players["full"]
    models = {}

    def forecast(a, b):
        assert not set(series[a]) & set(series[b])
        key = (a.tobytes(), b.tobytes())
        if key not in models:
            q = (
                binary(
                    z.reshape(-1, z.shape[2]), labels.ravel(), (live & a[:, None]).ravel(), np.repeat(b, 10)
                ).reshape(-1, 10)
                * live[b]
            )
            mass = counts(q)
            p = [(value(base[k], change, y, branch, a, b) * mass).sum(1) for k in ("lean", "direct")]
            models[key] = (p[0] + p[1]) / 2
        return models[key]

    rows = []
    for split in ("maps", "teams", "extra"):
        out = []
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"fusevalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            saved = (f["win_lean_full_5"] + f["win_direct_full_5"]) / 2
        for a, b in sets(d, n, r, split):
            prior = np.full(len(r), np.nan)
            idx = np.flatnonzero(a)
            for tr, te in GroupKFold(3).split(idx, groups=series[idx]):
                fit, score = np.isin(r, r[idx[tr]]), np.isin(r, r[idx[te]])
                assert not (fit & b).any() and not (score & b).any()
                prior[score] = forecast(fit, score)
            prior[b] = forecast(a, b)
            np.testing.assert_array_equal(np.isfinite(prior), a | b)
            out.append((a, b, prior))
        train, test, prior = map(np.stack, zip(*out, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        pred = np.where(test, prior, 0).sum(0)[use]
        np.testing.assert_allclose(saved, pred, atol=1e-11, rtol=0)
        np.savez_compressed(OUT / f"fuseprior-{split}-local.npz", r=r, tick=t, train=train, test=test, prior=prior)
        rows.append(
            dict(
                split=split,
                groups=len(out),
                n=use.sum(),
                fewest_series=min(len(set(series[a])) for a in train),
                train_min=train.sum(1).min(),
                train_max=train.sum(1).max(),
                max_error=abs(pred - saved).max(),
                brier=((pred - y[use]) ** 2).mean(),
            )
        )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "fuseprior.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
