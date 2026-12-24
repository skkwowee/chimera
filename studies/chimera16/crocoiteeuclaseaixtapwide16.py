"""First qualifying fresh shot per opposing listener across postplants."""

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteeuclaseaixfit16 import data
from crocoiteeuclaseaixtaporient16 import OUT, angle, compare, folds, grid, rounds
from recoverfield16 import rays


def sample(d, trace=False):
    with np.load(OUT / "fusekit-local.npz") as z:
        starts = dict(zip(z["r"], z["tick"] - np.rint(z["clock"] * 64).astype(int), strict=True))
    records = []
    for r, start, _, x, e in rounds(d):
        used = set()
        gun = e[:, :, 4]
        for t in np.flatnonzero(gun.sum(1) == 1):
            if t < 16:
                continue
            v = gun[t].argmax()
            prior = gun[t - 16 : t].any(0)
            live = x[t, :, 0] > 0
            if prior[v] or not live[v]:
                continue
            team = np.arange(10) // 5 == v // 5
            candidates = live & team & ~prior
            if candidates.sum() < 2:
                continue
            for u in np.flatnonzero(live & ~team):
                if u in used:
                    continue
                vec = x[t, :, 2:5] - x[t, u, 2:5]
                vec[:, 2] += -19 - 14 * x[t, :, 7] + 18 * x[t, u, 7]
                dist = np.linalg.norm(vec, axis=1).clip(1)
                direction = vec / dist[:, None]
                off = angle(x[t, u], direction)
                if off[v] < 35:
                    continue
                good = candidates & (off >= 35) & (direction @ direction[v] < np.cos(np.deg2rad(30)))
                if not good.any():
                    continue
                used.add(u)
                future = x[t + 1 : t + 33, u]
                align = ((angle(future[:, None, :], direction[None]) <= 15) & (future[:, None, 0] > 0)).any(0)
                for w in np.flatnonzero(good):
                    extra = ()
                    if trace:
                        history = x[t - 16 : t + 33, u]
                        frames = np.arange(49).clip(max=len(history) - 1)
                        valid = (history[frames, 0] > 0) & (np.arange(49) < len(history))
                        errors = angle(history[frames, None, :], direction[None, [v, w]])
                        extra = (errors, valid)
                    records.append(
                        (
                            r,
                            start + t - starts[r],
                            u,
                            v,
                            w,
                            x[[t - 16, t - 8, t]],
                            align[[v, w]],
                            e[t - 15 : t + 1, :, 6].any(0),
                            *extra,
                        )
                    )
    return map(np.array, zip(*records, strict=True))


def panel(trace=False):
    b, d, src, n, _ = data()
    r, elapsed, u, v, w, x, y, steps, *extra = sample(d, trace)
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    j = np.arange(len(r))
    pose = np.zeros((len(j), 3, 10, 14), "f")
    pose[:, :, :, :5] = x[:, :, :, 2:7]
    pose[:, :, :, 5] = x[:, :, :, 0]
    pose[:, :, :, 11] = x[:, :, :, 7]
    flat = pose.reshape(-1, 10, 14)
    wall, smoke = rays(
        d.iloc[r.repeat(3)].reset_index(drop=True), flat, ((elapsed[:, None] + [-16, -8, 0]) / 64).ravel()
    )
    wall = wall.reshape(-1, 3, 10, 10)
    clear = wall & ~smoke.reshape(wall.shape)
    view = degrees(flat).reshape(wall.shape)
    damage = x[j, 1, u, 0] > x[j, 2, u, 0]

    def design(a):
        off = view[j, :, u, a]
        back = view[j, :, a, u]
        vis = clear[j, :, u, a]
        dist = np.linalg.norm(x[j, 2, u, 2:5] - x[j, 2, a, 2:5], axis=1)
        speed = np.linalg.norm(x[j, 2, a, 2:5] - x[j, 1, a, 2:5], axis=1)
        return np.c_[
            u // 5,
            x[j, 2, u, 0] / 100,
            x[j, 2, a, 0] / 100,
            damage,
            off[:, 2] / 90,
            (off[:, 1] - off[:, 2]) / 45,
            np.exp(-back[:, 2] / 15),
            np.log1p(dist),
            speed / 32,
            vis[:, 2],
            vis.mean(1),
            steps[j, a],
        ]

    base = np.stack([design(v), design(w)], axis=1).reshape(len(j) * 2, -1)
    return b, d, r, u, v, w, y, base, wall, j, damage, lookup, code, view, extra


def main():
    b, d, r, u, v, w, y, base, wall, j, damage, lookup, code, view, _ = panel()
    shooter = np.tile([1, 0], len(j))
    fake = np.random.default_rng(219).integers(0, 2, len(j))
    designs = dict(base=base, shot=np.c_[base, shooter], random=np.c_[base, np.c_[fake, 1 - fake].ravel()])
    blocked = ~(wall[j, :, u, v] | wall[j, :, u, w]).any(1)
    groups = dict(all=j >= 0, blocked=blocked, clean=blocked & ~damage, ct=u >= 5, t=u < 5)
    rows = []
    counts = []
    for tag, m in groups.items():
        counts.append(
            dict(
                scope=tag,
                rounds=len(np.unique(r[m])),
                listeners=len(np.unique(np.c_[r[m], u[m]], axis=0)),
                pairs=m.sum(),
                source_only=(y[m, 0] & ~y[m, 1]).sum(),
                other_only=(y[m, 1] & ~y[m, 0]).sum(),
                both=y[m].all(1).sum(),
            )
        )
    print(pd.DataFrame(counts), flush=True)
    for k, tr, te in folds(b, np.array([lookup[c] for c in code[r]])):
        assert not tr[te, j].any()
        weights = np.repeat(tr / np.bincount(r)[r] / 2, 2, axis=1)
        values = {}
        observed = y[:, 0].astype(float) - y[:, 1]
        for name, z in designs.items():
            pen = np.full((len(tr), z.shape[1] + 1), 5.0)
            p = grid(z, y.ravel() * 0.998 + 0.001, weights, pen)[te.repeat(2), np.arange(len(z))].reshape(-1, 2)
            gap = p[:, 0] - p[:, 1]
            values[name] = np.c_[(p - y) ** 2, (gap - observed) ** 2, gap]
        values["observed"] = np.c_[np.zeros((len(j), 3)), observed]
        values["zero"] = np.zeros_like(values["observed"])
        for scope, m in groups.items():
            compare(
                rows,
                d,
                r,
                m,
                0,
                scope,
                k[:-1],
                values,
                [("shot", "base"), ("shot", "random"), ("observed", "zero")],
                ["shooter", "alternative", "gap_mse", "gap"],
            )
    df = pd.DataFrame(rows)
    df = df[(df.design != "observed_vs_zero") | ((df.split == "strict") & (df.endpoint == "gap"))]
    df.to_csv(OUT / "crocoiteeuclaseaixtapwide.csv", index=False, float_format="%.10f")
    pd.DataFrame(counts).to_csv(OUT / "crocoiteeuclaseaixtapwidecounts.csv", index=False)


if __name__ == "__main__":
    main()
