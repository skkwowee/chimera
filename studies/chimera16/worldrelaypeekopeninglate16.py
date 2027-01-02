"""Predict the first helper and enemy pair with 500–1000 ms warning."""

import argparse

import numpy as np
import pandas as pd
from worldrelayparity16 import OUT, cohort
from worldrelaypeekjointfocus16 import logistic


def project(d, x, helpers, enemy, a, b, view):
    from recoverfield16 import degrees, rays
    from worldrelaypeekwall16 import feasible

    with np.load(OUT / "exactgrid-local.npz") as f:
        pos = pd.Index(f["r"]).get_indexer(d.key)
        assert (pos >= 0).all()
        np.testing.assert_array_equal(f["tick"][pos], d.tick)
        j = int(np.flatnonzero(f["offsets"] == -16).item())
        old = f["x"][pos, j]
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v[(old[:, :, 5] <= 0) | (x[:, :, 5] <= 0)] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    forward = feasible(d, x, v)
    wrong = v.copy()
    wrong[helpers] = np.roll(v[helpers].reshape(-1, 4, 3), 1, axis=1).reshape(-1, 3)
    moves = dict(
        helper=forward * helpers[:, :, None],
        enemy=forward * enemy[:, :, None],
        both=forward,
        reverse=feasible(d, x, -v),
        swap=feasible(d, x, wrong),
    )
    n = len(d)
    width = len(moves)
    frame = d.iloc[np.repeat(np.arange(n), width)].reset_index(drop=True)
    future = np.repeat(x[:, None], width, axis=1)
    future[:, :, :, :3] += np.stack(list(moves.values()), axis=1)
    poses = future.reshape(-1, 10, 15)
    wall, smoke = rays(frame, poses, frame.age.to_numpy())
    clear = (wall & ~smoke & (poses[:, :, 14, None] < 0.1)).reshape(n, width, 10, 10)
    aim = np.exp(-degrees(poses) / 20).reshape(clear.shape)
    r = np.arange(n)[:, None]
    result = {}
    for k, key in enumerate(moves):
        line = clear[r, k, a, b]
        focus = aim[r, k, a, b]
        result[key] = np.stack([line, focus, line * focus], 2) - view
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", action="store_true")
    motion = parser.parse_args().motion
    stem = "worldrelaypeekopeningmove16" if motion else "worldrelaypeekopeninglate16"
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
    counts = []
    for label, m in [
        ("all", a >= 0),
        ("recent_exchange", exchange),
        ("fired_only", fire & ~exchange),
        ("quiet", quiet),
        ("quiet_screened", quiet & ~sight),
    ]:
        counts.append(
            dict(
                group=label,
                pairs=m.sum(),
                hits=first[m].sum(),
                early=(first & ~late & m).sum(),
                late=late[m].sum(),
                late_rounds=(late & m).any(1).sum(),
            )
        )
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
    models = dict(
        base=basic, current=np.concatenate([basic, view], 2), swap=np.concatenate([basic, np.roll(view, 4, axis=1)], 2)
    )
    tasks = [("any", first), ("late", late), ("quiet_late", late & quiet)]
    if motion:
        delta = project(d, x, helpers, enemy, a, b, view)
        eligible = quiet & ~sight
        assert (eligible & late).sum() == 71
        h = delta["helper"][:, :, 0] > 0
        v = delta["enemy"][:, :, 0] > 0
        both = delta["both"][:, :, 0] > 0
        counts = []
        for label, m in [
            ("screened", eligible),
            ("helper_only", h & ~v),
            ("enemy_only", v & ~h),
            ("either", h & v),
            ("combined_only", both & ~h & ~v),
            ("combined", both),
            ("reverse", delta["reverse"][:, :, 0] > 0),
            ("swap", delta["swap"][:, :, 0] > 0),
        ]:
            sel = m & eligible
            counts.append(
                dict(
                    group=label,
                    pairs=sel.sum(),
                    rounds=sel.any(1).sum(),
                    early=(sel & first & ~late).sum(),
                    late=(sel & late).sum(),
                )
            )
        base = models["current"]
        models = {"base": base, **{key: np.concatenate([base, val], 2) for key, val in delta.items()}}
        tasks = [("quiet_late", late & quiet), ("screened", late & eligible)]
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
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
                if task == "quiet_late":
                    p[~quiet] = 0
                if task == "screened":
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
                        median_ms=np.median(stamp[good, j[good]]) * 1000 / 64 if len(good) else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / f"{stem}_scores.csv", index=False)


if __name__ == "__main__":
    main()
