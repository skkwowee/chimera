"""Separate shooter and target motion with approximate movement clearance."""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, clear, rtcore_scene
from worldrelaypeekcost16 import fit
from worldrelaypeekreveal16 import OUT, choice, damage, history, inputs, inventory, models, rays, snapshots


def feasible(d, x, v, *, floor=True):
    out = v.copy()
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, i = np.where((x[ix, :, 5] > 0) & (np.linalg.norm(v[ix], axis=2) > 0))
        r = ix[a]
        start = x[r, i, :3]
        end = start + v[r, i]
        ok = ~clear(scene, end + [0, 0, 18], end - [0, 0, 24]) if floor else np.ones(len(r), bool)
        for h in [18, 46]:
            ok &= clear(scene, start + [0, 0, h], end + [0, 0, h])
        out[r[~ok], i[~ok]] = 0
        del mesh, scene, tri
    return out


def projections(d, i, j, z):
    old, x = snapshots(d)[0][:, :2].transpose(1, 0, 2, 3)
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    checked = feasible(d, x, v)
    print("stopped", np.sum((x[:, :, 5] > 0) & (checked != v).any(2)))
    first = (np.arange(10) < 5)[None, :, None]
    velocities = np.stack([v, checked, checked * first, checked * ~first, feasible(d, x, -v)], 1)
    n = len(d)
    future = np.repeat(x[:, None], 5, axis=1)
    future[:, :, :, :3] += velocities
    frame = d.iloc[np.repeat(np.arange(n), 5)].reset_index(drop=True)
    wall, smoke = rays(frame, future.reshape(-1, 10, 15), frame.age.to_numpy())
    line = (wall & ~smoke).reshape(n, 5, 10, 10) & (x[:, None, :, 14, None] < 0.1)
    r = np.arange(n)[:, None]
    result = dict(base=z)
    for key, index in [("raw", 0), ("both", 1), ("shooter", 2 + i // 5), ("target", 2 + j // 5), ("reverse", 4)]:
        cols = []
        for u, w, k in [(i, j, 7), (j, i, 8)]:
            exposed = line[r, index, u, w] & ~z[:, :40, k].astype(bool)
            cols.extend([exposed, exposed * z[:, :40, k - 2]])
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        result[key] = np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)
    return result


def run():
    d, _, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    designs = projections(d, i, j, burst["count"])
    hit = damage(d, i, j)
    win = d.win.to_numpy(copy=True)
    mapping = np.eye(3)[np.pad(np.where(i // 5 == d.k.to_numpy()[:, None] // 5, 1, 2), ((0, 0), (0, 1)))]
    observed = mapping[np.arange(n), y, 1:]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekreveal16_scores.csv")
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
        _, beta = fit(np.c_[direct, observed], win, None, s, masks=masks, coefficients=True)
        logits = (direct * beta[:, :-2]).sum(1)[:, None] + np.c_[np.zeros(n), beta[:, -2:]]
        conditional = 1 / (1 + np.exp(-logits))
        for label, target in [("hit", hit), ("kill", y)]:
            truth = np.eye(41)[target]
            losses = {}
            for key, z in designs.items():
                pred = choice(z, target, np.ones(n), masks)
                joint = pred[:, :40]
                cond = joint / joint.sum(1, keepdims=True)
                losses[key] = dict(joint=((pred - truth) ** 2).sum(1), identity=((cond - truth[:, :40]) ** 2).sum(1))
                if label == "kill":
                    state = np.einsum("np,npc->nc", pred, mapping)
                    losses[key]["winner"] = ((state * conditional).sum(1) - win) ** 2
            if label == "hit":
                prior = old.query("split==@split and label=='all' and task=='joint' and ref=='base'").iloc[0]
                np.testing.assert_allclose(
                    [losses[k]["joint"].mean() for k in ["raw", "base"]], [prior.brier, prior.baseline], atol=1e-7
                )
            for task in losses["base"]:
                keep = target < 40 if task == "identity" else np.ones(n, bool)
                denom = np.bincount(s, weights=keep)[draws].sum(1)
                for key, ref in [
                    ("shooter", "base"),
                    ("target", "base"),
                    ("both", "base"),
                    ("both", "raw"),
                    ("both", "reverse"),
                    ("both", "shooter"),
                    ("both", "target"),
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
    print(df.query("split=='series' and (ref=='base' or task=='joint')").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekwall16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
