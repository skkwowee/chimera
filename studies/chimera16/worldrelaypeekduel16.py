"""Pair-specific resources and aim at the least lateral displacement."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees
from worldrelaypeekcost16 import OUT, cohort, fit, reach


def pairs(d, x, visible, angle, friends, m):
    cost = np.full(visible.shape, np.inf)

    def collect(r, i, j, side, shift, ok):
        cost[r, i, j] = np.minimum(cost[r, i, j], np.where(ok, abs(shift), np.inf))

    ext = reach(d, x, visible, angle, friends, m, collect=collect)
    valid = friends[:, :, None] & m[:, None, :]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    least = np.where(valid, np.minimum(cost, cost.transpose(0, 2, 1)), np.inf)
    shortest = least.min((1, 2), keepdims=True)
    active = np.isfinite(shortest)
    ties = active & (least == shortest)
    close = active & valid & (dist == np.where(valid, dist, np.inf).min((1, 2), keepdims=True))
    print("active, visible, tied", active.sum(), (shortest == 0).sum(), (ties.sum((1, 2)) > 1).sum())
    peer = rotate(friends | m)
    live = friends | m
    row = np.arange(len(x))[:, None]
    assert live[row, peer][live].all() and ((peer != np.arange(10)) | ~live).all()
    wrong = x.copy()
    wrong[:, :, 3:8] = x[row, peer, 3:8]

    def make(pose, error, sel):
        weights = sel / sel.sum((1, 2), keepdims=True).clip(min=1)
        resources = pose[:, :, 5:8] / [100, 100, 5000]
        delta = resources[:, :, None] - resources[:, None, :]
        aim = np.exp(-error / 20)
        diff = aim - aim.transpose(0, 2, 1)
        return np.c_[(weights[:, :, :, None] * delta).sum((1, 2)), (weights * diff).sum((1, 2))]

    ext.update(
        pair=make(x, angle, ties),
        near=make(x, angle, close),
        wrong=make(wrong, degrees(wrong), ties),
        active=active.ravel(),
    )
    ext["ties"] = ties
    ext["close"] = close
    return ext


def audit(d, ext, changed, lead):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    rows = []
    for n in np.flatnonzero(changed):
        key = d.key.iloc[n]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, b, gun, evt, _ = log[lo:hi].T
        (j,) = np.flatnonzero((evt == 1) & (stamp == d.tick.iloc[n] + lead[n]))
        if not (gun[j] == 1 and 0 <= a[j] < 10 and 0 <= b[j] < 10 and a[j] // 5 != b[j] // 5 and ext["active"][n]):
            continue
        for rule in ["ties", "close"]:
            mask = ext[rule][n]
            hit = bool(mask[a[j], b[j]] or mask[b[j], a[j]])
            rows.append(dict(rule=rule, hit=int(hit), credit=hit / mask.sum()))
    print(pd.DataFrame(rows).groupby("rule").agg({"hit": ["sum", "size"], "credit": "sum"}))


def run():
    d, lead, _, designs, s, teams, pair, r, change = cohort(details=True, geometry=lambda *args: args)
    ext = pairs(d, *designs["geometry"])

    y = d.win.to_numpy(copy=True)
    changed = (lead <= 192) & (change != 0)
    extend = changed & (change == 1)
    audit(d, ext, changed, lead)
    truth = np.eye(3)[changed.astype(int) + extend.astype(int)]
    gear = np.rint(r[:, [2, 5]] * 5000) / [5, 4]
    matched = (gear.min(1) >= 3500) & (np.abs(gear[:, 0] - gear[:, 1]) <= 750)
    base = np.c_[designs["pool"], r, ext["distance"], ext["current"]]
    first = np.c_[base, ext["move"][:, ::2]]
    control = np.c_[first, ext["active"]]
    features = dict(
        base=base,
        first=first,
        control=control,
        aim=np.c_[control, ext["pair"][:, -1]],
        resources=np.c_[control, ext["pair"][:, :3]],
    )
    for key in ["pair", "near", "wrong"]:
        features[key] = np.c_[control, ext[key]]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekdrift16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {k: {} for k in ["event", "side", "next", "winner"]}
        for name, z in features.items():
            pred = fit(z, y, None, s, masks=masks)
            p = fit(z, changed, None, s, masks=masks)
            q = fit(z, extend, None, s, masks=[(a & changed, b) for a, b in masks])
            prob = np.c_[1 - p, p * (1 - q), p * q]
            losses["winner"][name] = (pred - y) ** 2
            losses["next"][name] = ((prob - truth) ** 2).sum(1)
            losses["event"][name] = (p - changed) ** 2
            losses["side"][name] = (q - extend) ** 2
        for task, bank in losses.items():
            assert all(np.isfinite(v).all() for v in bank.values())
            for scope, keep in [
                ("all", np.ones(len(s), bool)),
                ("matched", matched.copy()),
                ("access", ext["active"].copy()),
            ]:
                if task == "side":
                    keep &= changed
                if scope != "access":
                    refrow = old.query("split==@split and scope==@scope and task==@task and model=='first'").iloc[0]
                    np.testing.assert_allclose(
                        [bank["first"][keep].mean(), bank["base"][keep].mean()],
                        [refrow.brier, refrow.baseline],
                        atol=1e-7,
                    )
                denom = np.bincount(s, weights=keep)[draws].sum(1)
                assert (denom > 0).all()
                for name, ref in [
                    ("pair", "control"),
                    ("aim", "control"),
                    ("resources", "control"),
                    ("pair", "near"),
                    ("pair", "wrong"),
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
    print(df.query("split=='series' and scope=='all' and task in ['side','winner']").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekduel16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
