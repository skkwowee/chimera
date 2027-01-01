"""Test partial movement at rejected endpoints and global slowing."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcost16 import fit
from worldrelaypeekreveal16 import OUT, choice, damage, history, inputs, inventory, models, rays, snapshots
from worldrelaypeekwall16 import feasible


def projections(d, i, j, z):
    poses, left = snapshots(d)
    old, x = poses[:, :2].transpose(1, 0, 2, 3)
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    checked = feasible(d, x, v)
    rejected = (x[:, :, 5] > 0) & (checked != v).any(2)
    partial = checked.copy()
    for frac in [0.75, 0.5, 0.25]:
        move = feasible(d, x, v * frac)
        use = rejected & ~(partial != 0).any(2)
        partial[use] = move[use]
    names = ["raw", "freeze", "partial", "half", "slow"]
    velocities = np.stack([v, checked, partial, (v + checked) / 2, v / 2], 1)
    live = x[:, :, 5] > 0
    valid = live & (left[:, None] > 16) & (poses[:, 3, :, 5] > 0)
    rows = []
    for group, subset in [("all", live), ("rejected", rejected)]:
        keep = subset & valid
        for key, move in zip(["still"] + names, [np.zeros_like(v), *velocities.transpose(1, 0, 2, 3)]):
            err = np.linalg.norm((x[:, :, :2] + move[:, :, :2] - poses[:, 3, :, :2])[keep], axis=1)
            assert np.isfinite(err).all()
            rows.append(
                dict(
                    group=group,
                    model=key,
                    total=subset.sum(),
                    exit_count=(subset & (left[:, None] <= 16)).sum(),
                    dead=(subset & (left[:, None] > 16) & ~valid).sum(),
                    n=len(err),
                    mean=err.mean(),
                    median=np.median(err),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekstop16_motion.csv", index=False, float_format="%.6f")
    return projected_features(d, i, j, z, x, names, velocities)


def projected_features(d, i, j, z, x, names, velocities):
    n = len(d)
    count = len(names)
    future = np.repeat(x[:, None], count, axis=1)
    future[:, :, :, :3] += velocities
    frame = d.iloc[np.repeat(np.arange(n), count)].reset_index(drop=True)
    wall, smoke = rays(frame, future.reshape(-1, 10, 15), frame.age.to_numpy())
    line = (wall & ~smoke).reshape(n, count, 10, 10) & (x[:, None, :, 14, None] < 0.1)
    r = np.arange(n)[:, None]
    result = dict(base=z)
    for index, key in enumerate(names):
        cols = []
        for u, w, k in [(i, j, 7), (j, i, 8)]:
            exposed = line[r, index, u, w] & ~z[:, :40, k].astype(bool)
            cols.extend([exposed, exposed * z[:, :40, k - 2]])
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        result[key] = np.concatenate([z[:, :, :-2], extra, z[:, :, -2:]], 2)
    return result


def run(
    project=projections,
    comparisons=(
        ("partial", "freeze"),
        ("partial", "raw"),
        ("partial", "half"),
        ("slow", "raw"),
        ("partial", "base"),
    ),
    filename="worldrelaypeekstop16_scores.csv",
    observer=None,
):
    d, _, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    n = len(d)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    designs = project(d, i, j, burst["count"])
    hit = damage(d, i, j)
    win = d.win.to_numpy(copy=True)
    mapping = np.eye(3)[np.pad(np.where(i // 5 == d.k.to_numpy()[:, None] // 5, 1, 2), ((0, 0), (0, 1)))]
    observed = mapping[np.arange(n), y, 1:]
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekwall16_scores.csv")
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
                if observer is not None and label == "hit":
                    observer(d, i, j, split, key, pred, hit)
                joint = pred[:, :40]
                cond = joint / joint.sum(1, keepdims=True)
                losses[key] = dict(joint=((pred - truth) ** 2).sum(1), identity=((cond - truth[:, :40]) ** 2).sum(1))
                if label == "kill":
                    state = np.einsum("np,npc->nc", pred, mapping)
                    losses[key]["winner"] = ((state * conditional).sum(1) - win) ** 2
            if label == "hit":
                prior = old.query(
                    "split==@split and label=='hit' and task=='joint' and model=='both' and ref=='raw'"
                ).iloc[0]
                np.testing.assert_allclose(
                    [losses[k]["joint"].mean() for k in ["freeze", "raw"]], [prior.brier, prior.baseline], atol=1e-7
                )
            for task in losses["base"]:
                keep = target < 40 if task == "identity" else np.ones(n, bool)
                denom = np.bincount(s, weights=keep)[draws].sum(1)
                for key, ref in comparisons:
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
    df.to_csv(OUT / filename, index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
