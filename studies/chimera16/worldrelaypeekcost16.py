"""Lateral displacement needed to open first and second sightlines at an opening kill."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from worldrelayparity16 import OUT, cohort, fit


def reach(d, x, visible, angle, friends, m, *, collect=None):
    smoke = clouds(d.assign(seconds=d.age))
    cost = np.full(visible.shape, np.inf)
    valid = (friends[:, :, None] & m[:, None, :]) | (m[:, :, None] & friends[:, None, :])
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        z, i, j = np.where(valid[ix])
        r = ix[z]
        start = x[r, i, :3]
        target = x[r, j, :3]
        side = (target - start)[:, [1, 0, 2]] * [-1, 1, 0]
        side /= np.linalg.norm(side, axis=1, keepdims=True).clip(min=1)
        body = target.copy()
        body[:, 2] += 45 - 14 * x[r, j, 11]
        head = target.copy()
        head[:, 2] += 64 - 18 * x[r, j, 11]
        for shift in [0, -40, 40, -80, 80, -160, 160]:
            stop = (start + side * shift).astype(np.float32)
            eye = stop.copy()
            eye[:, 2] += 64 - 18 * x[r, i, 11]
            ok = (
                (clear(scene, eye, body) | clear(scene, eye, head))
                & ~obscured(smoke, r, eye, body)
                & (x[r, i, 14] < 0.1)
            )
            if shift:
                for h in [18, 46]:
                    ok &= clear(scene, start + [0, 0, h], stop + [0, 0, h])
                ok &= ~clear(scene, stop + [0, 0, 18], stop - [0, 0, 24])
            else:
                np.testing.assert_array_equal(ok, visible[r, i, j])
            if collect is not None:
                collect(r, i, j, side, shift, ok)
            cost[r, i, j] = np.minimum(cost[r, i, j], np.where(ok, abs(shift), np.inf))
        del mesh, scene, tri
    peer = rotate(friends | m)
    wrong = x.copy()
    wrong[:, :, 3:5] = x[np.arange(len(x))[:, None], peer, 3:5]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)

    def summarize(v):
        result = []
        for us in [friends, m]:
            best = np.sort(v * us[:, :, None], axis=1)[:, -2:].max(2)
            result.append(best[:, ::-1])
        return np.column_stack(result)

    for h in [0, 40, 80, 160]:
        print("reach", h, summarize(cost <= h).sum(0), flush=True)
    free = np.exp(-cost / 100)
    return dict(
        current=summarize(cost == 0),
        distance=summarize(valid * np.exp(-dist / 600)),
        move=summarize(free),
        aim=summarize(free * np.exp(-angle / 30)),
        swap=summarize(free * np.exp(-degrees(wrong) / 30)),
    )


def run():
    d, lead, _, designs, s, teams, pair, r, change = cohort(details=True, geometry=lambda *args: args)
    ext = reach(d, *designs["geometry"])
    y = d.win.to_numpy(copy=True)
    changed = (lead <= 192) & (change != 0)
    extend = changed & (change == 1)
    truth = np.eye(3)[changed.astype(int) + extend.astype(int)]
    pool = designs["pool"]
    x = np.c_[pool, r]
    gear = np.rint(r[:, [2, 5]] * 5000) / [5, 4]
    matched = (gear.min(1) >= 3500) & (np.abs(gear[:, 0] - gear[:, 1]) <= 750)
    assert matched.sum() == 444
    base = np.c_[x, ext["distance"], ext["current"]]
    move = np.c_[base, ext["move"]]
    features = dict(
        full=x,
        base=base,
        first=np.c_[base, ext["move"][:, ::2]],
        move=move,
        aim=np.c_[move, ext["aim"]],
        swap=np.c_[move, ext["swap"]],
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
                    ("base", "full"),
                    ("first", "base"),
                    ("move", "first"),
                    ("move", "base"),
                    ("aim", "move"),
                    ("aim", "swap"),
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
    df.to_csv(OUT / "worldrelaypeekcost16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
