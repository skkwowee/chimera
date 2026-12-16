"""Measure within-half ordering after matching the resources of both sides."""

import sys

import numpy as np
import pandas as pd
from openpairs15 import pairs
from quietgate15 import gate
from roundcontrast15 import MODES
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights


def economic(d, h, n, transfer):
    totals = h[:, -1, :, 5:9].reshape(len(d), 2, 5, 4).sum(2)
    x = np.c_[totals.reshape(len(d), -1), totals[:, 0] - totals[:, 1], d.seconds.to_numpy()]
    full = (h[:, -1, :, 5] > 0).all(1)
    p = np.full(n, np.nan)
    for f in range(8):
        tr, te = partition(d, f)
        for name in [None] if not transfer else sorted(d.iloc[te]["map"].unique()):
            same = d["map"].eq(name).to_numpy()
            train = tr[~same[tr] & full[tr]]
            test = te[same[te]] if name else te
            model = HistGradientBoostingClassifier(
                max_iter=45,
                max_leaf_nodes=8,
                min_samples_leaf=80,
                l2_regularization=5,
                early_stopping=False,
                random_state=15,
            )
            wt = round_weights(d.iloc[train])
            model.fit(x[train], d.win.to_numpy()[train], sample_weight=wt / wt.mean())
            p[test] = model.predict_proba(x[test])[:, 1]
    assert np.isfinite(p).all()
    return totals[:n], p


def main(transfer):
    from features14 import development

    d, h, _, _ = development()
    dev, _, models = load_forecasts()
    n = len(dev)
    prefix = "roundcontrastmaps" if transfer else "roundcontrast"
    totals, p = economic(d, h, n, transfer)
    y = dev.win.to_numpy().astype(int)
    full = (h[:n, -1, :, 5] > 0).all(1) & (dev["round"].to_numpy() <= 24)
    a, b = pairs(dev, full)
    assert len(set(zip(a, b, strict=True))) == len(a)
    objective = h[:n, -1, 0, 13]
    keep = (objective[a] == objective[b]) & (y[a] != y[b])
    a, b = a[keep], b[keep]
    health, _, equip, _ = np.abs(totals[a] - totals[b]).max(1).T
    matched = (equip <= 2500) & (health <= 50)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    forecasts = dict(candidate=models["candidate"]["win"][:, 1], equipment=totals[:, 0, 2] - totals[:, 1, 2], economy=p)
    forecasts["trailing"] = h[:n, -1, 5, 9] - h[:n, -1, 0, 9]
    gap = np.abs(dev["round"].to_numpy()[a] - dev["round"].to_numpy()[b])
    for mode in MODES:
        forecasts[mode] = np.load(DEST / f"{prefix}-{mode}.npy").mean(0)
    results = []
    for group, mask in [
        ("all", np.ones(len(a), bool)),
        ("adjacent", gap == 1),
        ("far", gap >= 5),
        ("matched", matched),
        ("quiet_matched", matched & quiet[a] & quiet[b]),
        ("other", ~matched),
    ]:
        hits = {key: 0.5 + 0.5 * np.sign((v[a] - v[b]) * (y[a] - y[b])) for key, v in forecasts.items()}
        frame = pd.DataFrame(hits).assign(series=dev.series.to_numpy()[a])
        means = frame[mask].groupby("series").mean()
        for key in means.columns:
            diff = (means.paired - means[key]).to_numpy()
            lo, hi = np.quantile(np.random.default_rng(1515).choice(diff, (20000, len(diff))).mean(1), [0.025, 0.975])
            results.append(
                dict(
                    group=group,
                    pairs=mask.sum(),
                    series=len(diff),
                    control=key,
                    reference=means[key].mean(),
                    paired=means.paired.mean(),
                    gain=diff.mean(),
                    lower=lo,
                    upper=hi,
                    improved=(diff > 0).sum(),
                )
            )
    table = pd.DataFrame(results)
    print(table[table.control != "paired"].round(5).to_string(index=False))
    table.to_csv(DEST / f"{prefix}_matched.csv", index=False)


if __name__ == "__main__":
    main("--maps" in sys.argv)
