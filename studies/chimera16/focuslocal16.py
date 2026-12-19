"""Separate the fitted width term from refit spillover on the same development folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from blindguard16 import main
from history16 import OUT, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression


def audit(d, models, pre, event, multi):
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    z = models["width"]
    np.testing.assert_array_equal(z[:, :-1], models["common"])
    use = pre[:n] & event[:n]
    active = use & (abs(z[:n, -1]) > 1e-8)
    assert not (active & ~multi[:n]).any()
    saved = pd.read_csv(Path(__file__).parent / "development/focusfate.csv")
    rows = []
    keys = ["series", "demo", "round"]
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        baseline, full, zero = np.zeros((3, n))
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[use[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for matrix, out in [(models["common"], baseline), (z, full)]:
                fit = LogisticRegression(C=0.1, max_iter=400).fit(matrix[tr], y[tr])
                out[te] = fit.predict_proba(matrix[te])[:, 1]
            masked = z[te].copy()
            masked[:, -1] = 0
            zero[te] = fit.predict_proba(masked)[:, 1]
        assert (full[use] > 0).all()
        np.testing.assert_allclose(full[~active], zero[~active], atol=1e-10)
        target = saved[(saved.split == split) & (saved.model == "width")].iloc[0]
        for label, delta in dict(refit=full - baseline, direct=full - zero, spill=zero - baseline).items():
            pred = np.clip(ref + 0.5 * delta, 0, 1)
            gain = (ref - y[:n]) ** 2 - (pred - y[:n]) ** 2
            if label == "refit":
                np.testing.assert_allclose(w @ gain, target.gain, atol=1e-9)
            for name, mask in dict(
                all=use, active=active, no_multi=use & ~multi[:n], cancelled=use & multi[:n] & ~active
            ).items():
                if not mask.any():
                    continue
                cohort = dev.loc[mask].copy()
                cohort["pos"] = np.flatnonzero(mask)
                first = cohort.sort_values("seconds").drop_duplicates(keys)
                loss = gain[first.pos.to_numpy()]
                fw = weights(first)
                by = pd.Series(loss * fw).groupby(first.series.to_numpy()).sum()
                maps = pd.Series(loss * fw).groupby(first["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        contrast=label,
                        scope=name,
                        windows=mask.sum(),
                        rounds=len(first),
                        series=len(by),
                        first_gain=fw @ loss,
                        first_positive=(by > 0).sum(),
                        maps=len(maps),
                        maps_positive=(maps > 0).sum(),
                        conditional=w[mask] @ gain[mask] / w[mask].sum(),
                        **interval(dev, w, gain * mask),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "focuslocal.csv", index=False)


if __name__ == "__main__":
    main("health", diagnostic=audit)
