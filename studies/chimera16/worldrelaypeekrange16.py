"""Active firearm class by range and two-snapshot item transitions."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypeekgun16 import OUT, choice, inputs, inventory, models, weapons


def designs(d, i, j, z):
    prior = weapons(d, previous=True)
    now = weapons(d)
    live = np.arange(10) != d.v.to_numpy()[:, None]
    peer = rotate(live)
    row = np.arange(len(d))[:, None]
    assert live[row, peer][live].all()
    classes = [
        ["ak47", "m4a1", "m4a1_silencer", "aug", "sg556", "galilar", "famas"],
        ["awp", "ssg08", "scar20", "g3sg1"],
        ["mp5sd", "mp7", "mp9", "mac10", "ump45", "p90", "bizon"],
        ["deagle", "elite", "glock", "hkp2000", "usp_silencer", "tec9", "p250", "fiveseven", "cz75a", "revolver"],
    ]
    group = np.stack([np.isin(now, c) for c in classes], 2)
    flag = now != ""
    group = np.concatenate([group, (flag & ~group.any(2))[:, :, None]], 2)
    changed = np.stack([(prior == "") & flag, (prior != "") & ~flag, (prior != "") & flag & (prior != now)], 2)
    print("blank to gun, gun to blank, gun to other gun", changed[live].sum(0))

    def roles(v):
        return np.concatenate([v[row, i], v[row, j]], 2)

    def add(*extra):
        a = np.pad(np.concatenate(extra, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([z[:, :, :-2], a, z[:, :, -2:]], 2)

    gun = roles(group)
    # Channel four is exp(-3D distance/600) in the pair design.
    scale = z[:, :40, 4:5]
    assert (scale > 0).all() and (scale <= 1).all()
    interaction = gun * (scale - 0.35)
    return dict(
        base=z,
        gun=add(gun),
        distance=add(gun, interaction),
        switch=add(gun, roles(changed)),
        full=add(gun, interaction, roles(changed)),
        swap=add(gun, interaction, roles(changed[row, peer])),
    )


def damage(d, i, j, *, timing=False, horizon=32):
    lead = np.zeros(len(d), int)
    tied = np.zeros(len(d), bool)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    target = np.full(len(d), 40)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - row.tick
        good = (
            (dt > 0)
            & (dt <= horizon)
            & (kind == 0)
            & (hp > 0)
            & (gun == 1)
            & (a >= 0)
            & (a < 10)
            & (b >= 0)
            & (b < 10)
            & (a // 5 != b // 5)
        )
        if good.any():
            first = good & (dt == dt[good].min())
            lead[u] = dt[good].min()
            tied[u] = np.unique(a[first] * 10 + b[first]).size > 1
            matches = ((i[u, :, None] == a[first]) & (j[u, :, None] == b[first])).any(1)
            if matches.sum() == 1 and np.unique(a[first] * 10 + b[first]).size == 1:
                target[u] = matches.argmax()
    if timing:
        return target, lead, tied
    print("damage", sum(target < 40))
    return target


def run():
    d, _, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    _, bank = models(d, i, j, features["access"])
    z = inventory(d, i, j, bank["own"])["full"]
    features = designs(d, i, j, z)
    hit = damage(d, i, j)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekclip16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        for label, target in [("kill", y), ("hit", hit)]:
            truth = np.eye(41)[target]
            losses = {}
            for key, x in features.items():
                pred = choice(x, target, np.ones(n), masks)
                joint = pred[:, :40]
                cond = joint / joint.sum(1, keepdims=True)
                losses[key] = dict(joint=((pred - truth) ** 2).sum(1), identity=((cond - truth[:, :40]) ** 2).sum(1))
            for task, keep in [("joint", np.ones(n, bool)), ("identity", target < 40)]:
                if label == "kill":
                    refrow = old.query("split==@split and task==@task and model=='full' and ref=='base'").iloc[0]
                    np.testing.assert_allclose(losses["base"][task][keep].mean(), refrow.brier, atol=1e-7)
                denom = np.bincount(s, weights=keep)[draws].sum(1)
                for key, ref in [
                    ("gun", "base"),
                    ("distance", "gun"),
                    ("switch", "gun"),
                    ("full", "base"),
                    ("full", "swap"),
                ]:
                    err = losses[key][task]
                    delta = err - losses[ref][task]
                    boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / denom
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            label=label,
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
    df = pd.DataFrame(rows)
    print(df.query("split=='series'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekrange16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
