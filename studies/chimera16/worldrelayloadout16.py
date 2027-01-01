"""Ablate resource groups at the observed opening kill, development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelayparity16 import OUT, cohort, fit


def run():
    d, lead, _, designs, s, teams, pair, r, change = cohort(details=True)
    y = d.win.to_numpy(copy=True)
    changed = (lead <= 192) & (change != 0)
    extend = changed & (change == 1)
    pool = designs["pool"]
    clear = np.delete(pool, [3, 4], axis=1)
    x = np.c_[pool, r]
    gear = np.rint(r[:, [2, 5]] * 5000) / [5, 4]
    matched = (gear.min(1) >= 3500) & (np.abs(gear[:, 0] - gear[:, 1]) <= 750)
    assert np.all(gear > 0)
    loggap = np.log(gear[:, 0] / gear[:, 1])
    gap = (gear[:, 0] - gear[:, 1]) / 1000
    curves = np.c_[x, loggap, gap * (pool[:, 1] * 2 - 1)]
    features = dict(
        clear=clear,
        killer=pool,
        totals=np.c_[clear, r],
        full=x,
        no_hp=np.delete(x, [3, 10, 13], axis=1),
        no_armor=np.delete(x, [11, 14], axis=1),
        no_gear=np.delete(x, [4, 12, 15], axis=1),
        no_pressure=np.delete(x, np.arange(5, 10), axis=1),
        curves=curves,
    )
    old = pd.read_csv(Path(__file__).parent / "development/worldrelayfivefour16_scores.csv")
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        preds = {name: fit(z, y, None, s, masks=masks) for name, z in features.items()}
        for key in ["full", "curves"]:
            z = features[key]
            p = fit(z, changed, None, s, masks=masks)
            q = fit(z, extend, None, s, masks=[(a & changed, b) for a, b in masks])
            prob = np.c_[1 - p, p * (1 - q), p * q]
            # Only training rows contribute to the fitted conditional coefficients.
            _, beta = fit(np.c_[z, changed & ~extend, extend], y, None, s, masks=masks, coefficients=True)
            logits = (z * beta[:, :-2]).sum(1)[:, None] + np.c_[np.zeros(len(s)), beta[:, -2:]]
            preds["mix_" + key] = (prob / (1 + np.exp(-logits))).sum(1)
        losses = {key: (val - y) ** 2 for key, val in preds.items()}
        assert all(np.isfinite(loss).all() for loss in losses.values())
        for key, _model in [("full", "resources"), ("mix_full", "mixture")]:
            np.testing.assert_allclose(
                losses[key].mean(),
                old.query("split==@split and model==@_model and task=='winner'").brier.iloc[0],
                atol=1e-7,
            )
        for scope, keep in [
            ("all", np.ones(len(y), bool)),
            ("matched", matched),
            ("remaining", ~matched),
            ("wide", np.abs(gap) > 0.75),
            ("low_close", (~matched) & (np.abs(gap) <= 0.75)),
        ]:
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            assert (denom > 0).all()
            for name, ref in [
                ("killer", "clear"),
                ("totals", "clear"),
                ("full", "totals"),
                ("full", "no_hp"),
                ("full", "no_armor"),
                ("full", "no_gear"),
                ("full", "no_pressure"),
                ("curves", "full"),
                ("mix_full", "full"),
                ("mix_curves", "curves"),
            ]:
                delta = losses[name] - losses[ref]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=keep.sum(),
                        series=len(np.unique(s[keep])),
                        observed=y[keep].mean(),
                        predicted=preds[name][keep].mean(),
                        brier=losses[name][keep].mean(),
                        baseline=losses[ref][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(
        df.query("split=='series' or (scope=='matched' and model=='mix_full')")
        .drop(columns=["series", "observed", "predicted"])
        .to_string(index=False)
    )
    df.to_csv(OUT / "worldrelayloadout16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
