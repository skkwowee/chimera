"""Paired raw logistic forecasts for every preplant window, with and without multi-target width."""

import numpy as np
import pandas as pd
from blindguard16 import main
from history16 import OUT, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression


def audit(d, models, pre, event, multi):
    dev = load_forecasts()[0]
    n = len(dev)
    valid = pre[:n]
    y = d.win.to_numpy()
    w = weights(dev[valid])
    truth = y[:n][valid]
    rows = []
    for split in ("teams", "maps"):
        for mode in ("window", "series_round"):
            baseline, full, zero = np.zeros((3, n))
            visited = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visited[te] += 1
                sample = weights(d.iloc[tr]) * len(tr) if mode == "series_round" else None
                for key, out in [("common", baseline), ("width", full)]:
                    z = models[key]
                    fit = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr], sample_weight=sample)
                    out[te] = fit.predict_proba(z[te])[:, 1]
                masked = z[te].copy()
                masked[:, -1] = 0
                zero[te] = fit.predict_proba(masked)[:, 1]
            np.testing.assert_array_equal(visited, valid.astype(int))
            np.testing.assert_allclose(full[~multi[:n]], zero[~multi[:n]], atol=1e-10)
            for label, ref in [("refit", baseline), ("direct", zero)]:
                p = full[valid]
                q = ref[valid]
                b = (truth - q) ** 2
                gain = b - (truth - p) ** 2
                groups = dict(
                    all=valid,
                    active=valid & multi[:n],
                    one_only=valid & event[:n] & ~multi[:n],
                    outside=valid & ~event[:n],
                )
                assert sum(x.sum() for x in list(groups.values())[1:]) == valid.sum()
                for name, mask in groups.items():
                    keep = mask[valid]
                    rows.append(
                        dict(
                            split=split,
                            fit=mode,
                            contrast=label,
                            scope=name,
                            windows=keep.sum(),
                            baseline=w @ b,
                            brier=w @ ((truth - p) ** 2),
                            ece_change=score(p, truth, w)["ece"] - score(q, truth, w)["ece"],
                            conditional=w[keep] @ gain[keep] / w[keep].sum(),
                            **interval(dev[valid], w, gain * keep),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "focusglobal.csv", index=False)


if __name__ == "__main__":
    main("health", diagnostic=audit)
