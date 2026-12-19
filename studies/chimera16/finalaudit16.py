"""Cached development forecasts, freeze_combined with decay vs retained route model.

Paired series bootstrap with fixed decile calibration bins. Positive gains
favor the candidate. Omissions preserve relative weights without refitting.
Exploratory intervals do not account for model selection on the same data.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import score, weights


def losses(p, y):
    err = p - y
    ll = -np.log(np.where(y, p, 1 - p).clip(min=1e-7))
    residual = np.eye(10)[np.minimum((p * 10).astype(int), 9)] * err[:, None]
    return np.column_stack([err**2, ll, residual])


def metrics(v):
    return np.stack([v[..., 0], v[..., 1], abs(v[..., 2:]).sum(-1), v[..., 2:].sum(-1)], axis=-1)


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    s = pd.factorize(d.series)[0]
    assert len(np.unique(s)) == 16
    draw = np.random.default_rng(1515).integers(0, 16, (20000, 16))
    counts = np.eye(16)[draw].sum(1)
    check = pd.read_csv(OUT / "prefixmix.csv")
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")["combined"]
        freeze = np.load(OUT / f"freezescore-{split}-local.npz")
        combined = np.clip(patch + 0.5 * (freeze["freeze_weapons"] - freeze["both"]), 0, 1)
        old = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        decay = np.load(OUT / f"prefixfit-{split}-local.npz")["decay"]
        p = np.clip(combined + 0.5 * (decay - old), 0, 1)
        q = check.query("split==@split and reference=='combined' and freeze and fit=='decay'").iloc[0]
        np.testing.assert_allclose([w @ ((p - y) ** 2), score(p, y, w)["ece"]], [q.brier, q.ece], atol=1e-10, rtol=0)
        a, b = losses(ref, y), losses(p, y)
        gain = (a - b)[:, 0]
        masks = [("overall", "all", np.ones(len(d), bool))]
        for key in ("map", "series"):
            g = d[key].to_numpy()
            top = pd.Series(w * gain).groupby(g).sum().nlargest(2).index
            masks.append(("omit_top2_" + key, "+".join(map(str, top)), ~np.isin(g, top)))
            for label in np.unique(g):
                masks.append((key, str(label), g == label))
                if key == "map":
                    masks.append(("omit_map", str(label), g != label))
        for scope, label, keep in masks:
            ww = w * keep
            ww /= ww.sum()
            mass = np.bincount(s, weights=ww)
            stats = []
            for v in (a, b):
                sums = np.zeros((16, v.shape[1]))
                np.add.at(sums, s, ww[:, None] * v)
                observed = metrics(sums.sum(0))
                boot = metrics(counts @ sums / (counts @ mass)[:, None]) if scope == "overall" else None
                stats.append((observed, boot))
            oldm, newm = stats[0][0], stats[1][0]
            row = dict(
                split=split,
                scope=scope,
                label=label,
                windows=keep.sum(),
                series=(mass > 0).sum(),
                improved=(np.bincount(s, weights=ww * gain) > 0).sum(),
                weight=w[keep].sum(),
            )
            for j, name in enumerate(["brier", "logloss", "ece", "bias"]):
                row["ref_" + name] = oldm[j]
                row[name] = newm[j]
                if name == "bias":
                    continue
                row[name + "_gain"] = oldm[j] - newm[j]
                if scope == "overall":
                    row[name + "_low"], row[name + "_high"] = np.quantile(
                        stats[0][1][:, j] - stats[1][1][:, j], [0.025, 0.975]
                    )
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "finalaudit.csv", index=False)


if __name__ == "__main__":
    main()
