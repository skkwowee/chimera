"""Test projected escape and lead to death and first incoming damage after trading."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeektraderupdate16 import OUT, data, degrees, logistic, rays
from worldrelaypeekwall16 import feasible


def timing(d, lead, trader):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    death = np.full(len(d), 999)
    injury = death.copy()
    prior = np.zeros(len(d), bool)
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - row.tick - lead[u]
        target = b == trader[u]
        future = target & (dt > 0) & (dt <= 128)
        death[u] = dt[future & (kind == 1)].min(initial=999)
        hurt = (kind == 0) & (hp > 0) & (a >= 0) & (a < 10) & (a // 5 != b // 5) & (gun == 1)
        injury[u] = dt[future & hurt].min(initial=999)
        prior[u] = np.any(target & hurt & (dt >= -31) & (dt <= 0))
    return death, injury, prior


def main():
    d, lead, s, teams, pair, y, trader, _, old, x = data()
    death, injury, prior = timing(d, lead, trader)
    np.testing.assert_array_equal(y, death <= 128)
    r = np.arange(len(d))
    enemy = (x[:, :, 5] > 0) & (np.arange(10) // 5 != trader[:, None] // 5)
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    forward = feasible(d, x, v)
    backward = feasible(d, x, -v)
    actor = np.arange(10) == trader[:, None]
    moves = np.stack([v * 0, forward * actor[:, :, None], forward, backward * actor[:, :, None]], 1)
    future = np.repeat(x[:, None], 4, axis=1)
    future[:, :, :, :3] += moves
    frame = d.iloc[np.repeat(r, 4)].reset_index(drop=True)
    poses = future.reshape(-1, 10, 15)
    wall, smoke = rays(frame, poses, np.repeat(d.age.to_numpy() + lead / 64, 4))
    clear = (wall & ~smoke & (poses[:, :, 14, None] < 0.1)).reshape(len(d), 4, 10, 10)
    angle = np.exp(-degrees(poses) / 20).reshape(clear.shape)

    def access(k):
        sight = clear[r, k, :, trader] & enemy
        aim = angle[r, k, :, trader] * enemy
        distance = np.linalg.norm(future[:, k, :, :3] - future[r, k, trader, None, :3], axis=2)
        near = np.exp(-distance / 600) * enemy
        return np.column_stack([sight.sum(1), aim.max(1), (aim * sight).max(1), near.max(1), (near * sight).max(1)])

    now = access(0)
    base = np.column_stack([np.ones(len(d)), x[r, trader, 5:7] / 100, lead / 128, now])
    speed = np.linalg.norm(v[r, trader], axis=1) / 65
    designs = dict(compact=base, speed=np.c_[base, speed])
    for k, key in enumerate(["escape", "both", "reverse"], 1):
        designs[key] = np.c_[base, speed, (access(k) - now)[:, :3]]
    exposed = now[:, 0] > 0
    escaped = access(1)[:, 0] == 0
    rows = []
    counts = []

    def audit(label, take):
        ids = take & y
        counts.append(
            dict(
                group=label,
                n=take.sum(),
                deaths=ids.sum(),
                under250=sum(ids & (death < 16)),
                at_least500=sum(ids & (death >= 32)),
                prior_hits=sum(ids & prior),
                clean500=sum(ids & ~prior & (death >= 32) & (injury >= 32)),
                median_ms=np.median(death[ids]) * 1000 / 64 if ids.any() else np.nan,
            )
        )

    for label, mask in [
        ("all", np.ones(len(d), bool)),
        ("exposed", exposed),
        ("projected_clear", exposed & escaped),
        ("still_exposed", exposed & ~escaped),
        ("new_exposure", ~exposed & ~escaped),
    ]:
        audit(label, mask)
    old_scores = pd.read_csv(Path(__file__).parent / "development/worldrelaypeektraderupdate16_scores.csv")
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, d.attrs["map_series"][f] if name == "map" else s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in [("all", y), ("late", y & (death >= 32))]:
            for key, z in designs.items():
                p = logistic(z[:, None, :], target[:, None], masks)[:, 0]
                loss = (p - target) ** 2
                if key == "compact":
                    ref = loss
                    if task == "all":
                        np.testing.assert_allclose(
                            loss.mean(), old_scores.query("split==@name and model=='compact'").brier.iloc[0], atol=1e-8
                        )
                delta = loss - ref
                boot = np.bincount(s, weights=delta, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                top = np.argsort(-p)[:30]
                if name == "series" and task == "all":
                    audit(key, np.isin(r, top))
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=key,
                        events=target.sum(),
                        brier=loss.mean(),
                        delta=delta.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                        correct30=target[top].sum(),
                        mean30=p[top].mean(),
                    )
                )
    for key, values in [("scores", rows), ("counts", counts)]:
        table = pd.DataFrame(values)
        print(table.to_string(index=False))
        table.to_csv(OUT / f"worldrelaypeektraderescape16_{key}.csv", index=False)


if __name__ == "__main__":
    main()
