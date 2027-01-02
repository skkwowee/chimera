"""Compare feasible lateral steps with straight-line projections at opening."""

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelayparity16 import OUT, cohort
from worldrelaypeekjointfocus16 import logistic
from worldrelaypeekwall16 import feasible


def prepare():
    d, _, _, design, s, teams, pair, resources, _ = cohort(details=True, geometry=lambda *args: args)
    x, clear, theta, friends, enemy = design["geometry"]
    angle = np.exp(-theta / 20)
    trader = d.k.to_numpy()
    live = friends | enemy
    r = np.arange(len(d))
    d.attrs["map_series"] = {f: s[g] for f, g in d.groupby("map").indices.items()}
    death = np.full(len(d), 999)
    helpers = live & ~enemy & (np.arange(10) != trader[:, None])
    assert (helpers.sum(1) == 4).all()
    a = np.repeat(np.where(helpers)[1].reshape(-1, 4), 4, axis=1)
    b = np.tile(np.where(enemy)[1].reshape(-1, 4), (1, 4))
    idx = r[:, None]
    stamp = np.full(a.shape, 999)
    fire = np.zeros_like(a, bool)
    exchange = fire.copy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, src, dst, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick
        death[u] = dt[(dt > 0) & (dt <= 64) & (kind == 1) & (dst == trader[u])].min(initial=999)
        recent = (dt >= -31) & (dt <= 0) & (gun == 1)
        hurt = (kind == 0) & (gun == 1) & (hp > 0)
        fire[u] = np.isin(a[u], src[recent & (kind == 2)])
        for j, (h, v) in enumerate(zip(a[u], b[u])):
            forward = (src == h) & (dst == v)
            exchange[u, j] = np.any(recent & hurt & (forward | ((src == v) & (dst == h))))
            stamp[u, j] = dt[forward & hurt & (dt > 0) & (dt <= 64)].min(initial=999)
    onset = np.tile(stamp.reshape(-1, 4, 4).min(1), (1, 4))
    first = (stamp == onset) & (stamp < death[:, None])
    tied = np.tile(first.reshape(-1, 4, 4).sum(1) > 1, (1, 4))
    assert first.reshape(-1, 4, 4).any(1).sum() == 183
    print("ties", tied.sum() // 4)
    first &= ~tied
    late = first & (stamp >= 32)
    quiet = ~(fire | exchange)
    sight = clear[idx, a, b]
    aim = angle[idx, a, b]
    near = np.exp(-np.linalg.norm(x[idx, a, :3] - x[idx, b, :3], axis=2) / 600)
    state = np.repeat(np.c_[design["pool"], resources][:, None, :], 16, axis=1)
    basic = np.concatenate(
        [
            state,
            np.stack(
                [near, x[idx, a, 5] / 100, x[idx, b, 5] / 100, fire, exchange, angle[idx, b, a], clear[idx, b, a]], 2
            ),
        ],
        2,
    )
    view = np.stack([sight, aim, sight * aim], 2)

    return d, s, teams, pair, x, live, r, a, b, idx, stamp, late, quiet, sight, aim, basic, view, helpers, enemy


def main():
    stem = "worldrelaypeekopeningreach16"
    d, s, teams, pair, x, live, r, a, b, idx, stamp, late, quiet, sight, aim, basic, view, helpers, enemy = prepare()
    with np.load(OUT / "exactgrid-local.npz") as f:
        pos = pd.Index(f["r"]).get_indexer(d.key)
        assert (pos >= 0).all()
        np.testing.assert_array_equal(f["tick"][pos], d.tick)
        np.testing.assert_array_equal(f["offsets"][[3, 9]], [-16, 32])
        old, end = f["x"][pos][:, [3, 9]].transpose(1, 0, 2, 3)
        remaining = f["remaining"][pos] >= 32
        assert f["present"][pos, 9][remaining].all()
    eligible = quiet & ~sight
    valid = remaining[:, None] & (end[idx, a, 5] > 0) & (end[idx, b, 5] > 0)
    wall, smoke = rays(d, end, d.age.to_numpy() + 0.5)
    opened = valid & wall[idx, a, b] & ~smoke[idx, a, b] & (end[idx, a, 14] < 0.1)
    ready = opened & (degrees(end)[idx, a, b] <= 15)
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v[(old[:, :, 5] <= 0) | ~live] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    yaw = np.deg2rad(x[:, :, 3])
    side = np.stack([-np.sin(yaw), np.cos(yaw), yaw * 0], 2)
    moves = [v, 2 * v] + [side * k for k in (-100, -50, 50, 100)]
    frame = d.iloc[np.repeat(r, len(moves))].reset_index(drop=True)
    poses = np.repeat(x[:, None], len(moves), axis=1).reshape(-1, 10, 15)
    checked = feasible(frame, poses, np.stack(moves, 1).reshape(-1, 10, 3)).reshape(len(d), len(moves), 10, 3)
    steps = [checked[:, j] for j in (0, 1)]
    for mask in (helpers, enemy):
        steps.extend(checked[:, j] * mask[:, :, None] for j in range(2, 6))
    width = len(steps)
    frame = d.iloc[np.repeat(r, width)].reset_index(drop=True)
    poses = np.repeat(x[:, None], width, axis=1)
    poses[:, :, :, :3] += np.stack(steps, 1)
    poses = poses.reshape(-1, 10, 15)
    wall, smoke = rays(frame, poses, frame.age.to_numpy())
    clear = (wall & ~smoke & (poses[:, :, 14, None] < 0.1)).reshape(len(d), width, 10, 10)
    projected = np.stack([clear[idx, j, a, b] for j in range(width)], 2)
    straight = projected[:, :, :2].any(2)
    lateral = projected[:, :, 2:].any(2)
    counts = []
    for label, m in [
        ("all", eligible),
        ("straight", straight),
        ("lateral", lateral),
        ("lateral_only", lateral & ~straight),
        ("neither", ~lateral & ~straight),
    ]:
        sel = m & eligible
        counts.append(
            dict(
                group=label,
                n=sel.sum(),
                competing=(sel & ~valid).sum(),
                opened=opened[sel].sum(),
                ready=ready[sel].sum(),
                late=late[sel].sum(),
                open_late=(opened & late & sel).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
    base = np.concatenate([basic, view, projected[:, :, :2]], 2)
    extra = np.stack([projected[:, :, 2:6].mean(2), projected[:, :, 6:].mean(2), lateral, lateral * aim], 2)
    models = dict(
        base=base, reach=np.concatenate([base, extra], 2), swap=np.concatenate([base, np.roll(extra, 4, axis=1)], 2)
    )
    tasks = [("opened", eligible & opened), ("ready", eligible & ready), ("late", eligible & late)]
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "map":
                tr = ~np.isin(s, d.attrs["map_series"][f])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in tasks:
            for model, z in models.items():
                p = logistic(z, target, masks)
                p[~eligible] = 0
                loss = ((p - target) ** 2).mean(1)
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                j = p.argmax(1)
                top = np.argsort(-p[r, j])[:30]
                good = top[target[top, j[top]]]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top, j[top]].mean(),
                        top30=len(good),
                        false_calls=30 - len(good),
                        coverage=len(good) / target.sum(),
                        median_ms=np.median(stamp[good, j[good]]) * 1000 / 64
                        if len(good) and task == "late"
                        else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / f"{stem}_scores.csv", index=False)


if __name__ == "__main__":
    main()
