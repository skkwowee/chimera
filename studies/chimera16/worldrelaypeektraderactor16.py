"""First enemy to damage the trader within two seconds, or no hit."""

import numpy as np
import pandas as pd
from worldrelaychoice16 import choice
from worldrelaypeektraderescape16 import OUT, data, degrees, feasible, rays, rotate, timing


def main():
    d, lead, s, teams, pair, _, trader, _, old, x = data()
    _, injury, prior = timing(d, lead, trader)
    r = np.arange(len(d))
    enemy = (x[:, :, 5] > 0) & (np.arange(10) // 5 != trader[:, None] // 5)
    v = x[:, :, :3] - old[:, :, :3]
    v[:, :, 2] = 0
    v *= np.minimum(1, 65 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=1))
    forward = feasible(d, x, v)
    backward = feasible(d, x, -v)
    peer = rotate(x[:, :, 5] > 0)
    assert (peer[enemy] != np.where(enemy)[1]).all()
    shuffled = feasible(d, x, v[r[:, None], peer])
    moves = np.stack([v * 0] + [a * enemy[:, :, None] for a in (forward, backward, shuffled)], 1)
    width = moves.shape[1]
    future = np.repeat(x[:, None], width, axis=1)
    future[:, :, :, :3] += moves
    frame = d.iloc[np.repeat(r, width)].reset_index(drop=True)
    poses = future.reshape(-1, 10, 15)
    wall, smoke = rays(frame, poses, np.repeat(d.age.to_numpy() + lead / 64, width))
    clear = (wall & ~smoke & (poses[:, :, 14, None] < 0.1)).reshape(len(d), width, 10, 10)
    angle = np.exp(-degrees(poses) / 20).reshape(clear.shape)
    assert (enemy.sum(1) == 4).all()
    actors = np.where(enemy)[1].reshape(-1, 4)
    i = r[:, None]
    t = trader[:, None]
    y = np.full(len(d), 4)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u, row in enumerate(d.itertuples()):
        if injury[u] > 128:
            continue
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        ids = np.unique(
            a[
                (tick == row.tick + lead[u] + injury[u])
                & (b == trader[u])
                & (kind == 0)
                & (gun == 1)
                & (hp > 0)
                & (a >= 0)
                & (a < 10)
                & (a // 5 != b // 5)
            ]
        )
        assert len(ids) == 1 and ids[0] in actors[u], (u, ids)
        y[u] = np.flatnonzero(actors[u] == ids[0])[0]
    event = y < 4

    def access(k):
        sight = clear[i, k, actors, t]
        aim = angle[i, k, actors, t]
        return [sight, aim, aim * sight]

    sight, aim, aligned = access(0)
    near = np.exp(-np.linalg.norm(x[i, actors, :3] - x[i, t, :3], axis=2) / 1000)
    ones = np.ones_like(near)
    base = [
        ones,
        near,
        aim,
        sight,
        aligned,
        sight * near,
        x[i, actors, 5] / 100,
        angle[i, 0, t, actors],
        np.linalg.norm(v[i, actors], axis=2) / 65,
        ones * x[i, t, 5] / 100,
        ones * prior[:, None],
        ones * lead[:, None] / 128,
    ]
    new = access(1)[0] & ~sight
    counts = []
    scores = []
    groups = [("all", r >= 0), ("no_recent_hit", ~prior)]
    for group, m in groups:
        selected = m & new.any(1)
        counts.append(
            dict(
                group=group,
                n=m.sum(),
                hits=(event & m).sum(),
                nearest_correct=((near.argmax(1) == y) & m).sum(),
                new_access_cases=selected.sum(),
                hit_cases=(selected & event).sum(),
                new_actor_first=(selected & event & new[r, y.clip(max=3)]).sum(),
            )
        )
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
        for k, model in enumerate(["current", "forward", "reverse", "swap"]):
            extra = [a.astype(float) - b for a, b in zip(access(k), access(0))] if k else []
            z = np.pad(np.stack(base + extra + [ones * 0, ones * 0], 2), ((0, 0), (0, 1), (0, 0)))
            z[:, 4, -2] = 1
            p = choice(z, y, np.ones(len(d)), masks)
            loss = ((p - np.eye(5)[y]) ** 2).sum(1)
            if k == 0:
                ref = loss
            pick = p[:, :4].argmax(1)
            conf = p[r, pick]
            correct = pick == y
            for group, m in groups:
                top = np.argsort(np.where(m, conf, -1))[-20:]
                good = top[correct[top]]
                e = m & event
                delta = np.bincount(s, (loss - ref) * m, minlength=size)[draws].sum(1) / np.bincount(
                    s, m, minlength=size
                )[draws].sum(1)
                occ = -np.log(np.where(event, 1 - p[:, 4], p[:, 4]))[m].mean()
                ident = -np.log(p[e, y[e]] / (1 - p[e, 4])).mean()
                joint = -np.log(p[r, y])[m].mean()
                assert np.isclose(joint, occ + ident * e.sum() / m.sum())
                scores.append(
                    dict(
                        split=name,
                        model=model,
                        group=group,
                        brier=loss[m].mean(),
                        lo=np.quantile(delta, 0.025),
                        hi=np.quantile(delta, 0.975),
                        occurrence=occ,
                        identity=ident,
                        joint=joint,
                        actor_correct=correct[m].sum(),
                        top20_correct=len(good),
                        false_calls=20 - len(good),
                        forecast=conf[top].mean(),
                        coverage=len(good) / e.sum(),
                        median_ms=np.median(injury[good]) * 1000 / 64,
                    )
                )
    for suffix, rows in [("counts", counts), ("scores", scores)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / f"worldrelaypeektraderactor16_{suffix}.csv", index=False)
        print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
