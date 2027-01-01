"""Opening-kill crossfire geometry on comparable loadouts and all rounds."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees
from worldrelayparity16 import OUT, cohort, fit


def geometry(x, clear, angle, friends, m):
    live = friends | m
    peer = rotate(live)
    row = np.arange(len(x))[:, None]
    assert live[row, peer][live].all() and ((peer != np.arange(10)) | ~live).all()
    wrong = x.copy()
    wrong[:, :, 3:5] = x[row, peer, 3:5]
    pos = x[:, :, :3]
    delta = pos[:, :, None] - pos[:, None, :]
    distance = np.linalg.norm(delta, axis=3)
    unit = delta / np.maximum(distance[:, :, :, None], 1)
    i, j = np.triu_indices(10, 1)
    cos = (unit[:, i] * unit[:, j]).sum(3)
    sep = np.sqrt(np.clip((1 - cos) / 2, 0, 1))

    def side(us, them):
        mates = us[:, :, None] & us[:, None, :] & ~np.eye(10, dtype=bool)
        nearest = np.where(mates, distance, np.inf).min(2)
        isolated = (1 - np.exp(-nearest / 600)) * us
        open_line = clear & us[:, :, None] & them[:, None, :]
        shared = open_line[:, i] & open_line[:, j]
        wide = shared & (cos < np.cos(np.pi / 4))
        print("shared, wide", shared.any((1, 2)).sum(), wide.any((1, 2)).sum())

        def strength(error):
            aim = np.exp(-error / 30)
            return (shared * sep * np.minimum(aim[:, i], aim[:, j])).max((1, 2))

        return dict(
            spacing=np.c_[isolated.max(1), isolated.sum(1) / us.sum(1)],
            lines=np.c_[shared.any((1, 2)), (shared * sep).max((1, 2))],
            aim=strength(angle),
            swap=strength(degrees(wrong)),
        )

    a, b = side(friends, m), side(m, friends)
    return {key: np.c_[a[key], b[key]] for key in a}


def run():
    d, lead, _, designs, s, teams, pair, r, change = cohort(details=True, geometry=geometry)
    ext = designs["geometry"]
    y = d.win.to_numpy(copy=True)
    changed = (lead <= 192) & (change != 0)
    extend = changed & (change == 1)
    truth = np.eye(3)[changed.astype(int) + extend.astype(int)]
    pool = designs["pool"]
    x = np.c_[pool, r]
    gear = np.rint(r[:, [2, 5]] * 5000) / [5, 4]
    matched = (gear.min(1) >= 3500) & (np.abs(gear[:, 0] - gear[:, 1]) <= 750)
    assert matched.sum() == 444
    basic = pool[:, :3]
    both = np.c_[ext["spacing"], ext["lines"], ext["aim"]]
    features = dict(
        clock=basic,
        tactical=np.c_[basic, both],
        full=x,
        spacing=np.c_[x, ext["spacing"]],
        lines=np.c_[x, ext["lines"]],
        all=np.c_[x, both],
        swap=np.c_[x, ext["spacing"], ext["lines"], ext["swap"]],
    )
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelayfivefour16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {"winner": {}, "next": {}}
        for name, z in features.items():
            pred = fit(z, y, None, s, masks=masks)
            p = fit(z, changed, None, s, masks=masks)
            q = fit(z, extend, None, s, masks=[(a & changed, b) for a, b in masks])
            prob = np.c_[1 - p, p * (1 - q), p * q]
            losses["winner"][name] = (pred - y) ** 2
            losses["next"][name] = ((prob - truth) ** 2).sum(1)
        for task, bank in losses.items():
            assert all(np.isfinite(v).all() for v in bank.values())
            np.testing.assert_allclose(
                bank["full"].mean(),
                old.query("split==@split and task==@task and model=='resources'").brier.iloc[0],
                atol=1e-7,
            )
            for scope, keep in [("all", np.ones(len(s), bool)), ("matched", matched)]:
                denom = np.bincount(s, weights=keep)[draws].sum(1)
                for name, ref in [
                    ("tactical", "clock"),
                    ("spacing", "full"),
                    ("lines", "full"),
                    ("all", "full"),
                    ("all", "swap"),
                ]:
                    delta = bank[name] - bank[ref]
                    boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=name,
                            ref=ref,
                            n=keep.sum(),
                            brier=bank[name][keep].mean(),
                            baseline=bank[ref][keep].mean(),
                            delta=delta[keep].mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("split=='series'").to_string(index=False))
    df.to_csv(OUT / "worldrelayangles16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
