"""Active gun controls and nested exact ordered call calibration."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekclip16 import OUT, choice, fit, inputs, inventory, models


def weapons(d, *, previous=False):
    frame = 0 if previous else 1
    tick_index = 1 if previous else 4
    items = []
    for h in range(4):
        with np.load(OUT / f"camelliacue-{h}-local.npz") as f:
            items.append((f["kills"], f["weapon"][:, frame], f["x"][:, frame]))
    keys, names, pose = [np.concatenate(a) for a in zip(*items, strict=True)]
    idx = pd.MultiIndex.from_arrays(keys.T).get_indexer(pd.MultiIndex.from_frame(d[["key", "tick", "k", "v"]]))
    assert (idx >= 0).all()
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            np.testing.assert_array_equal(f["x"][g.row.to_numpy(), tick_index], pose[idx[g.index]])
    if previous:
        assert (pose[idx, :, 5] > 0).all()
    return names[idx]


def run():
    d, lead, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    _, bank = models(d, i, j, features["access"])
    inv = inventory(d, i, j, bank["own"])
    attacker = np.delete(inv["full"], np.arange(-6, -2), 2)
    names = weapons(d)
    guns = [
        "ak47",
        "m4a1",
        "m4a1_silencer",
        "awp",
        "ssg08",
        "famas",
        "galilar",
        "mp9",
        "mac10",
        "deagle",
        "glock",
        "usp_silencer",
    ]
    cat = np.stack([names != ""] + [names == gun for gun in guns], axis=2)
    active = cat[np.arange(n)[:, None], i]
    print(
        "known active guns",
        sum((names[np.arange(n)[:, None], np.arange(10)] != "")[np.arange(10) != d.v.to_numpy()[:, None]]),
    )

    def add(z):
        return np.concatenate([z[:, :, :-2], np.pad(active, ((0, 0), (0, 1), (0, 0))), z[:, :, -2:]], 2)

    designs = dict(base=inv["base"], attacker=attacker, gun=add(inv["base"]), both=add(attacker), full=inv["full"])
    truth = np.eye(41)[y]
    valid = y < 40
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekroles16_scores.csv")
    rows = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        losses = {}
        for key, z in designs.items():
            pred = choice(z, y, np.ones(n), masks)
            joint = pred[:, :40]
            cond = joint / joint.sum(1, keepdims=True)
            losses[key] = dict(joint=((pred - truth) ** 2).sum(1), identity=((cond - truth[:, :40]) ** 2).sum(1))
            if key not in ["full", "both"] or split != "series":
                continue
            raw = joint.max(1)
            hit = joint.argmax(1) == y
            calibrated = np.full(n, np.nan)
            for tr, te in masks:
                g = s % 4
                nested = [(tr, te)] + [(tr & (g != h), tr & (g == h)) for h in np.unique(g[tr])]
                p = choice(z, y, np.ones(n), nested)[:, :40]
                np.testing.assert_allclose(p[te], joint[te])
                c = p.max(1).clip(1e-6, 1 - 1e-6)
                design = np.c_[np.ones(n), np.log(c / (1 - c))]
                calibrated[te] = fit(design, p.argmax(1) == y, None, s, masks=[(tr, te)])[te]
            assert np.isfinite(calibrated).all()
            for mode, score in [("raw", raw), ("logistic", calibrated)]:
                for threshold in [0.3, 0.5]:
                    alert = score >= threshold
                    good = alert & hit
                    calls.append(
                        dict(
                            model=key,
                            mode=mode,
                            cut=threshold,
                            brier=((score - hit) ** 2).mean(),
                            calls=alert.sum(),
                            hits=good.sum(),
                            expected=score[alert].sum(),
                            false=sum(alert & ~hit),
                            timely=sum(good & (lead >= 16)),
                            second=sum(good & (lead >= 64)),
                        )
                    )
        refrow = old.query("split==@split and task=='identity' and model=='attacker' and ref=='base'").iloc[0]
        np.testing.assert_allclose(losses["attacker"]["identity"][valid].mean(), refrow.loss, atol=1e-7)
        for task, keep in [("joint", np.ones(n, bool)), ("identity", valid)]:
            denom = np.bincount(s, weights=keep)[draws].sum(1)
            for key, ref in [("gun", "base"), ("both", "gun"), ("both", "attacker"), ("both", "full")]:
                err = losses[key][task]
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=key,
                        ref=ref,
                        n=keep.sum(),
                        brier=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    for name, data in [("scores", rows), ("calls", calls)]:
        df = pd.DataFrame(data)
        print(df.head(8).to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeekgun16_{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
