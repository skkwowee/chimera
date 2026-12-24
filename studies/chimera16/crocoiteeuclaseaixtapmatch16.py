"""Earlier non-firing windows for the same off-axis opponent pair in the same round."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapwide16 import OUT, angle, data, folds, grid, rays, rounds


def pairs(d):
    with np.load(OUT / "fusekit-local.npz") as z:
        starts = dict(zip(z["r"], z["tick"] - np.rint(z["clock"] * 64).astype(int), strict=True))
    rows = []
    for r, start, _, x, e in rounds(d):
        gun = e[:, :, 4].astype(bool)
        used = set()
        for t in np.flatnonzero(gun.sum(1) == 1):
            if t < 64 or t + 32 >= len(x):
                continue
            v = gun[t].argmax()
            if gun[t - 16 : t, v].any() or x[t, v, 0] <= 0:
                continue
            times = t - np.arange(48, min(t - 15, 257), 16)
            times = np.r_[t, times[~gun[times[:, None] + np.arange(-16, 1), v].any(1)]]
            if len(times) < 2:
                continue
            for u in np.flatnonzero((x[t, :, 0] > 0) & (np.arange(10) // 5 != v // 5)):
                if (u, v) in used:
                    continue
                s = times
                a = x[s, u]
                b = x[s, v]
                vec = b[:, 2:5] - a[:, 2:5]
                vec[:, 2] += -19 - 14 * b[:, 7] + 18 * a[:, 7]
                dist = np.linalg.norm(vec, axis=1).clip(1)
                bearing = vec / dist[:, None]
                err = angle(a, bearing)
                drift = angle(x[s - 8, u], bearing) - err
                speed = np.linalg.norm(a[:, 2:5] - x[s - 8, u, 2:5], axis=1)
                combat = gun[s[:, None] + np.arange(-16, 0)].any((1, 2))
                good = (err >= 35) & (x[s - 16, u, 0] == a[:, 0]) & ~gun[s[:, None] + np.arange(-16, 1), u].any(1)
                good &= gun[s].sum(1) == (s == t)
                if not good[0]:
                    continue
                z = np.c_[err / 20, drift / 10, np.log(dist) / 0.35, speed / 18]
                delta = np.abs(z - z[0])
                ids = np.flatnonzero(good & (combat == combat[0]) & (delta.max(1) <= 1))[1:]
                if not len(ids):
                    continue
                used.add((u, v))
                for i in [0, *ids]:
                    k = s[i]
                    f = x[k + 1 : k + 33, u]
                    gain = err[i] - angle(f, bearing[i])
                    live = f[:, 0] > 0
                    yaw, pitch = np.deg2rad(a[i, 5:7])
                    forward = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
                    side = np.array([-np.sin(yaw), np.cos(yaw), 0])
                    mirror = bearing[i] - 2 * (bearing[i] @ side) * side
                    y = [
                        ((gain[:8] >= 20) & live[:8]).any(),
                        ((gain >= 20) & live).any(),
                        ((gain >= err[i] - 15) & live).any(),
                        ((angle(f, forward) >= 20) & live).any(),
                        ((err[i] - angle(f, mirror) >= 20) & live).any(),
                    ]
                    rows.append(
                        (
                            r,
                            u,
                            v,
                            k == t,
                            start + k - starts[r],
                            x[k],
                            z[i],
                            y,
                            combat[i],
                            delta[i] @ delta[i],
                            e[k - 15 : k + 1, v, 6].any(),
                            gun[k + 1 : k + 33, v].any(),
                        )
                    )
    r, u, v, shot, elapsed, x, z, y, combat, cost, step, later = map(np.array, zip(*rows, strict=True))
    pose = np.zeros((len(r), 10, 14), "f")
    pose[:, :, :5] = x[:, :, 2:7]
    pose[:, :, 5] = x[:, :, 0]
    pose[:, :, 11] = x[:, :, 7]
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, elapsed / 64)
    j = np.arange(len(r))
    visible = wall[j, u, v] & ~smoke[j, u, v]
    starts = np.flatnonzero(shot)
    keep = []
    for a, b in zip(starts, np.r_[starts[1:], len(r)], strict=True):
        ids = np.arange(a + 1, b)
        ids = ids[(visible[ids] == visible[a]) & (step[ids] == step[a])]
        if len(ids):
            keep.extend([a, ids[cost[ids].argmin()]])
    i = np.array(keep)
    assert np.array_equal(r[i[::2]], r[i[1::2]])
    return r[i], shot[i], np.c_[z, combat, visible, step, elapsed / 640][i], y[i].astype(float), cost[i], later[i]


def main():
    b, d, src, n, _ = data()
    r, shot, x, y, cost, later = pairs(d)
    print(len(r) // 2, len(np.unique(r)), y[::2].sum(0), y[1::2].sum(0), flush=True)
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    source = np.array([lookup[c] for c in code[r]])
    for (_, tr, te), (_, m, f) in zip(
        folds(b, src), folds(b, np.array([lookup[c] for c in code[n["r"]]])), strict=True
    ):
        assert (tr == m).all() and (te == f).all()
    rows = []

    def report(split, metric, one, two):
        for scope, mask in dict(
            all=shot,
            silent=shot & ~np.repeat(later[1::2], 2),
            blocked=shot & (x[:, 5] == 0),
            tight=shot & (np.repeat(cost[1::2], 2) < 0.5),
            quiet=shot & (x[:, 4] == 0),
        ).items():
            i = np.flatnonzero(mask)
            ids, inv = np.unique(r[i], return_inverse=True)
            series, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
            counts = np.bincount(inv)
            weights = np.random.default_rng(462).multinomial(
                len(series), np.full(len(series), 1 / len(series)), size=2500
            )
            weights = weights / (weights @ np.bincount(group))[:, None]
            for k, label in enumerate(
                ["toward_minus_mirror"] if metric == "net" else ["early", "turn", "align", "any_turn", "mirror"]
            ):
                a, c = [np.bincount(inv, weights=t[i, k]) / counts for t in (one, two)]
                lo, hi = np.quantile(weights @ np.bincount(group, weights=a - c), [0.025, 0.975])
                rows.append(
                    [
                        split,
                        metric,
                        scope,
                        label,
                        len(i),
                        len(ids),
                        len(series),
                        a.mean(),
                        c.mean(),
                        (a - c).mean(),
                        lo,
                        hi,
                    ]
                )

    report("paired", "rates", y, np.roll(y, -1, axis=0))
    diff = y[:, 1] - y[:, 4]
    report("paired", "net", diff[:, None], np.roll(diff, -1)[:, None])
    j = np.arange(len(r))
    for k, tr, te in folds(b, source):
        assert not tr[te, j].any()
        loss = []
        for z in [np.c_[x, shot], x]:
            pen = np.full((len(tr), z.shape[1] + 1), 4.0)
            p = np.stack([grid(z, label * 0.998 + 0.001, tr / np.bincount(r)[r], pen)[te, j] for label in y.T], 1)
            err = (p - y) ** 2
            loss.append((err + np.roll(err, -1, axis=0)) / 2)
        report(k[:-1], "brier", *loss)
    cols = ["split", "metric", "scope", "label", "pairs", "rounds", "series", "one", "two", "delta", "low", "high"]
    pd.DataFrame(rows, columns=cols).to_csv(OUT / "crocoiteeuclaseaixtapmatch.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
