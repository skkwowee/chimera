"""Prospective first CT arrivals at three radii before a first defuse."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapsmoke16 import OUT, compare, data, folds, grid
from crocoiteeuclasespurdata16 import resources
from fuseclock16 import rounds


def sample(d):
    with np.load(OUT / "fusekit-local.npz") as kit:
        starts = dict(zip(kit["r"], kit["tick"] - np.rint(kit["clock"] * 64).astype(int), strict=True))
    samples = {rad: [] for rad in (100, 200, 350)}
    for r, start, bomb, x, _ in rounds(d):
        live = x[:, :, 0] > 0
        active = live[:, 5:] & (x[:, 5:, 1] > 0)
        taps = np.flatnonzero(active.any(1))
        end = taps[0] if len(taps) else len(x)
        dist = np.linalg.norm(x[:, 5:, 2:5] - bomb, axis=2)
        for rad, rows in samples.items():
            inside = live[:, 5:] & (dist <= rad)
            for slot in range(5):
                hits = np.flatnonzero(inside[32:end, slot])
                if not len(hits):
                    continue
                t = 32 + hits[0]
                if not live[t, :5].any():
                    continue
                later = np.flatnonzero(active[t + 1 :, slot])
                delay = later[0] + 1 if len(later) else 9999
                rows.append(
                    dict(
                        r=r,
                        tick=start + t,
                        age=t,
                        elapsed=start + t - starts[r],
                        u=slot + 5,
                        x=x[t - 32 : t + 1].copy(),
                        bomb=bomb,
                        delay=delay,
                    )
                )
    for rad, rows in samples.items():
        yield rad, {k: np.array([row[k] for row in rows]) for k in rows[0]}


def models(d, o):
    u = o["u"]
    j = np.arange(len(u))
    x = o["x"][:, -1]
    hp = x[:, :, 0] / 100
    live = hp > 0
    kit, _ = resources(d, o, live)
    near = np.exp(-np.linalg.norm(x[:, :, 2:5] - x[j, u, None, 2:5], axis=2) / 600) * live
    near[j, u] = 0
    p = o["x"][j, :, u]
    gap = o["bomb"][:, None, :] - p[:, :, 2:5]
    dist = np.linalg.norm(gap, axis=2)
    base = np.c_[
        live[:, :5].sum(1),
        live[:, 5:].sum(1) - 1,
        hp[:, :5].sum(1),
        hp[:, 5:].sum(1),
        hp[j, u],
        kit[j, u],
        o["age"] / 640,
        near[:, :5].max(1),
        near[:, 5:].max(1),
        dist[:, 32] / 100,
    ]

    def motion(t, turn=0):
        yaw, pitch = np.deg2rad(p[:, t, 5:7]).T
        yaw = yaw + turn
        look = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        vec = gap[:, t].copy()
        vec[:, 2] -= 64 - 18 * p[:, t, 7]
        aim = (look * vec).sum(1) / np.linalg.norm(vec, axis=1).clip(1)
        return np.c_[
            aim, (dist[:, t - 8] - dist[:, t]) / 32, np.linalg.norm(gap[:, t] - gap[:, t - 8], axis=1) / 32, p[:, t, 7]
        ]

    return dict(
        distance=base,
        move=np.c_[base, motion(32)],
        prior=np.c_[base, motion(16)],
        wrong=np.c_[base, motion(32, np.pi / 2)],
        raw=np.c_[base, motion(32)[:, 1:], p[:, 32, 6] / 90],
    )


def main():
    b, d, src, n, _ = data()
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = dict(zip(code[n["r"]], src, strict=True))
    mapped = np.array([lookup[x] for x in code[n["r"]]])
    for (_, tr, te), (_, m, f) in zip(folds(b, src), folds(b, mapped), strict=True):
        assert (tr == m).all() and (te == f).all()
    rows = []
    summary = []
    for radius, o in sample(d):
        r = o["r"]
        j = np.arange(len(r))
        z = models(d, o)
        delay = o["delay"]
        y = np.stack([delay <= t for t in (64, 128, 192)], 1)
        print(radius, len(r), y.sum(0), flush=True)
        for k, tr, te in folds(b, np.array([lookup[x] for x in code[r]])):
            assert not tr[te, j].any()
            weights = tr / np.bincount(r)[r]
            losses = {}
            for name, x in z.items():
                pen = np.full((len(tr), x.shape[1] + 1), 15.0)
                pen[:, :10] = 5
                pred = np.stack([grid(x, target * 0.998 + 0.001, weights, pen)[te, j] for target in y.T], 1)
                losses[name] = (pred - y) ** 2
                top = np.argsort(-pred[:, 1], kind="stable")[: round(len(r) * 0.2)]
                good = top[y[top, 1]]
                summary.append(
                    dict(
                        radius=radius,
                        split=k[:-1],
                        model=name,
                        reads=len(r),
                        positives=y[:, 1].sum(),
                        alerts=len(top),
                        hits=len(good),
                        precision=len(good) / len(top),
                        median_ticks=np.median(delay[good]) if len(good) else np.nan,
                    )
                )
            pairs = [("move", "distance"), ("move", "prior"), ("move", "wrong"), ("move", "raw"), ("raw", "distance")]
            compare(rows, d, r, r >= 0, 0, str(radius), k[:-1], losses, pairs, ["start64", "start128", "start192"])
    rows = [row for row in rows if not (row["scope"] == "350" and row["endpoint"] == "start64")]
    for name, values in [("tapradius", rows), ("tapradiusrates", summary)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
