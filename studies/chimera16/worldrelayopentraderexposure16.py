"""Sampled sightline history at 500 ms for damage and opening-side recovery."""

import numpy as np
import pandas as pd
from worldrelayopentraderrotate16 import OUT, landmark, logistic
from worldrelaypeekshotcontrol16 import degrees


def sight():
    d, side, base, _, poses, arms = landmark()
    x = poses[:, 2]
    n = len(d)
    with np.load(OUT / "exactgrid-local.npz") as f:
        k = f["killer"][np.searchsorted(f["r"], d.kill_row)]
    with np.load(OUT / "riebeckite_local/crocoitefeedray-sight-local.npz") as f:
        ix = pd.MultiIndex.from_arrays([f[c] for c in "rtpw"]).get_indexer(
            pd.MultiIndex.from_arrays([d.kill_row, d.kill_tick, k, d.fallen])
        )
        assert (ix >= 0).all()
        hs = np.searchsorted(f["hs"], [0, 8, 16, 24, 32])
        np.testing.assert_array_equal(f["hs"][hs], [0, 8, 16, 24, 32])
        view = f["view"][ix[:, None], hs]
    live = x[:, :, 5] > 0
    home = (np.arange(10) < 5) == side[:, None]
    a = np.where(live & home)[1].reshape(n, 4, 1)
    b = np.where(live & ~home)[1].reshape(n, 1, 5)
    i = np.arange(n)[:, None, None]
    left, right = np.broadcast_arrays(a, b)
    u = np.stack([left, right], axis=1).reshape(n, 40)
    v = np.stack([right, left], axis=1).reshape(n, 40)
    r = i[:, :, 0]
    angles = degrees(x)
    line = view[r, :, u, v]
    assert line.shape == (n, 40, 5)
    clear = line[:, :, -1] & (x[r, u, 14] < 0.1)
    aim = np.exp(-angles[r, u, v] / 10)
    return d, side, base, arms, x, k, a, b, u, v, r, line, clear, aim


def main():
    d, side, base, arms, x, _, a, b, u, v, r, line, clear, aim = sight()
    n = len(d)
    dist = np.linalg.norm(x[r, u, :3] - x[r, v, :3], axis=2)
    fresh = clear & ~line[:, :, :-1].any(2)
    persistent = clear & line.all(2)
    duration = line[:, :, :-1].mean(2)
    fired = np.zeros((n, 10), bool)
    damage = np.zeros((n, 10, 10), bool)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    for j, (key, t) in enumerate(zip(d.kill_row, d.kill_tick)):
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, tick, src, dst, gun, kind, hp = e[lo:hi].T
        ok = (src >= 0) & (src < 10) & (gun == 1)
        fired[j, src[ok & (kind == 2) & (tick > t) & (tick <= t + 32)]] = True
        mask = ok & (kind == 0) & (hp > 0) & (tick > t + 32) & (tick <= t + 64) & (dst >= 0) & (dst < 10)
        damage[j, src[mask], dst[mask]] = True
    y = damage[r, u, v]
    for label, m in dict(fresh=fresh, persistent=persistent, clear=clear).items():
        print(label, m.sum(), y[m].sum())
    edge = np.stack(
        [
            np.ones_like(aim),
            aim,
            clear,
            clear * aim,
            np.exp(-dist / 900),
            x[r, u, 5] / 100,
            x[r, v, 5] / 100,
            x[r, u, 7] / 5000,
            x[r, u, 9],
            fired[r, u],
            np.roll(clear * aim, 20, axis=1),
        ],
        axis=2,
    )
    hist = np.stack([fresh, persistent, duration, aim * duration, np.roll(duration, 20, axis=1)], axis=2)

    def pool(m):
        return m[:, :20].max(1) - m[:, 20:].max(1)

    now = np.c_[base, arms["motion"] * (2 * side.astype(float) - 1)[:, None]]
    swapped = x.copy()
    for group in (a[:, :, 0], b[:, 0, :]):
        swapped[r, group, 3:5] = x[r, np.roll(group, 1, axis=1), 3:5]
    wrong = np.c_[now, pool(clear * np.exp(-degrees(swapped)[r, u, v] / 10))]
    withaim = np.c_[now, pool(clear * aim)]
    withpast = np.c_[withaim, pool(fresh * aim), pool(persistent * aim), pool(duration * aim)]
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        for task, target, models in [
            ("damage", y, dict(current=edge, history=np.dstack([edge, hist]))),
            (
                "winner",
                (d.win.to_numpy() == side)[:, None],
                dict(
                    current=withaim[:, None, :],
                    route=now[:, None, :],
                    swap=wrong[:, None, :],
                    history=withpast[:, None, :],
                ),
            ),
        ]:
            losses = {}
            for model, z in models.items():
                pred = logistic(z, target, masks)
                loss = ((pred - target) ** 2).mean(1)
                losses[model] = loss
                boot = np.bincount(s, loss - losses["current"])[draws].sum(1) / np.bincount(s)[draws].sum(1)
                top = np.argsort(-pred.ravel())[:100]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        correct=target.ravel()[top].sum(),
                        forecast=pred.ravel()[top].mean(),
                        positive=target.sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(8).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderexposure16_scores.csv", index=False)


if __name__ == "__main__":
    main()
