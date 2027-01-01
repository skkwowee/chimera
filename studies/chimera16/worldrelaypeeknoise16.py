"""Disentangle candidate movement and other opponents' recorded emissions."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcues16 import OUT, choice, cues, inputs


def models(d, i, j, z):
    bank, shot, step = cues(d, i, j, z, emit=True)
    n = len(d)
    r = np.arange(n)[:, None]
    pos = np.empty((n, 3, 10, 3))
    for (series, demo), g in d.groupby(["series", "demo"]):
        with np.load(Path(os.environ["BRAUNITE_CACHE"]) / "crocoitefeed" / f"{series}_{demo}.npz") as f:
            ids = g.row.to_numpy()
            np.testing.assert_array_equal(f["t"][ids], g.tick)
            x = f["x"][ids, :5]
            assert (x[:, :2, :, 5] > 0).all()
            pos[g.index] = x[:, [0, 1, 4], :, :3]
    live = np.arange(10) != d.v.to_numpy()[:, None]
    speeds = []
    motion = []
    for h, dt in [(0, 0.5), (1, 0.25)]:
        v = (pos[:, 2, :, :2] - pos[:, h, :, :2]) / dt
        speed = np.linalg.norm(v, axis=2).clip(max=300) / 250
        speeds.append(speed)
        for u, w in [(i, j), (j, i)]:
            delta = pos[r, 2, w, :2] - pos[r, 2, u, :2]
            direction = delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)
            approach = (v[r, u] * direction).sum(2).clip(-300, 300) / 250
            motion.extend([speed[r, u], approach])

    def add(a, cols):
        extra = np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))
        return np.concatenate([a[:, :, :-2], extra, a[:, :, -2:]], 2)

    move = add(bank["damage"], motion)
    own = add(bank["full"], motion)
    controls = []
    noise = []
    rotated = []
    slots = np.arange(10)
    for u, w in [(i, j), (j, i)]:
        dist = np.linalg.norm(pos[r, 2, u, None, :] - pos[:, None, 2, :, :], axis=3)
        other = live[:, None, :] & (slots // 5 != u[:, :, None] // 5) & (slots != w[:, :, None])
        assert (other.sum(2) >= 3).all()
        weight = np.exp(-dist / 800) * other
        controls.extend([weight.max(2), (weight * speeds[1][:, None, :]).max(2)])
        # Cycle only other live opponents, preserving candidate histories.
        nxt = np.broadcast_to(slots, other.shape).copy()
        for offset in range(4, 0, -1):
            alt = slots // 5 * 5 + (slots + offset) % 5
            nxt = np.where(other[:, :, alt], alt, nxt)
        assert ((nxt != slots) | ~other).all()
        for source in [shot, step]:
            noise.append((weight * source[:, None, :]).max(2))
            rotated.append((weight * source[np.arange(n)[:, None, None], nxt]).max(2))
    context = add(own, controls)
    print("demos with no steps in windows", sum(~pd.Series((step > 0).any(1)).groupby([d.series, d.demo]).any()))
    available = pd.Series((step > 0).any(1)).groupby([d.series, d.demo]).transform("any").to_numpy()
    return available, dict(
        full=bank["full"], move=move, own=own, context=context, other=add(context, noise), swap=add(context, rotated)
    )


def run():
    d, lead, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    available, bank = models(d, i, j, features["access"])
    event = y < 40
    opener = d.k.to_numpy()
    actor = np.where(event, i[np.arange(n), y.clip(max=39)], -1)
    rows = []
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekcues16_scores.csv")
    for split, fold in [("series", s % 5), ("recorded", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            if split == "recorded":
                tr &= available
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        losses = {}
        for name, z in bank.items():
            prob = choice(z, y, np.ones(n), masks)
            joint = prob[:, :40]
            p = joint.sum(1)
            truth = np.eye(41)[y]
            side = i // 5 == opener[:, None] // 5
            losses[name] = dict(
                joint=((prob - truth) ** 2).sum(1),
                event=(p - event) ** 2,
                identity=((joint / p[:, None] - truth[:, :40]) ** 2).sum(1),
                side=((joint * side).sum(1) / p - (actor // 5 == opener // 5)) ** 2,
            )
        for task in losses["full"]:
            keep = event if task in ["identity", "side"] else np.ones(n, bool)
            if split == "recorded":
                keep = keep & available
            else:
                refrow = old.query("split==@split and task==@task and ref=='base' and model=='full'").iloc[0]
                np.testing.assert_allclose(losses["full"][task][keep].mean(), refrow.brier, atol=1e-7)
            for name, ref in [
                ("own", "move"),
                ("own", "full"),
                ("context", "own"),
                ("other", "context"),
                ("other", "swap"),
                ("other", "full"),
            ]:
                err = losses[name][task]
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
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
    df.to_csv(OUT / "worldrelaypeeknoise16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
