"""First sampled opening before the next death, plant or end. Spectator development only."""

import numpy as np
import pandas as pd
from gapcorner16 import paths
from worldpreaim16 import OFF, OUT, ROOT, degrees, development, fit, rays


def load():
    d = development()[0]
    parts = []
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            assert np.isin(z["r"], ids).all()
            parts.append(
                [z[k] for k in ("r", "t", "p", "w", "start", "remaining", "plant")]
                + [z["x"][:, np.isin(OFF, [-16, 0, 8, 16, 24, 32])]]
            )
    r, t, k, w, start, left, plant, x = [np.concatenate(v) for v in zip(*parts, strict=True)]
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    stop = np.minimum(left, plant - t)
    for a in range(len(r)):
        lo, hi = np.searchsorted(log[:, 0], [r[a], r[a] + 1])
        _, stamp, _, _, _, kind, _ = log[lo:hi].T
        times = stamp[(kind == 1) & (stamp >= t[a])] - t[a]
        assert (times == 0).any()
        if (times == 0).sum() > 1:
            stop[a] = 0
        elif (times > 0).any():
            stop[a] = min(stop[a], times[times > 0].min())
    n = np.arange(len(r))
    q = np.flatnonzero((stop > 0) & (x[n, 1, k, 5] > 0) & (x[n, 1, w, 5] == 0))
    assert len(np.unique(np.c_[r[q], t[q]], axis=0)) == len(q)
    return (
        d.iloc[r[q]].reset_index(drop=True).assign(trigger_row=r[q], trigger_tick=t[q], trigger_plant=plant[q]),
        x[q],
        k[q],
        t[q] - start[q],
        stop[q],
    )


def design(d, past, now, k, age, *, candidates=None):
    wall, smoke = rays(d, now, age / 64)
    u, i = np.where((now[:, :, 5] > 0) & (np.arange(10) // 5 != k[:, None] // 5) & ~wall[np.arange(len(k)), :, k])
    if candidates is not None:
        u, i = candidates
        assert (now[u, i, 5] > 0).all() and (i // 5 != k[u] // 5).all()
    j = k[u]
    angle = np.exp(-degrees(now) / 16)
    dist = np.linalg.norm(now[u, i, :3] - now[u, j, :3], axis=1)
    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2).clip(0, 70) / 70
    base = np.c_[
        np.ones(len(i)),
        np.exp(-dist / 600),
        angle[u, i, j],
        angle[u, j, i],
        smoke[u, i, j],
        now[u, i, 14].clip(0, 2),
        speed[u, i],
        speed[u, j],
        now[u, i, 5] / 100,
        now[u, j, 5] / 100,
        now[u, i, 9:12],
    ]
    if candidates is not None:
        base = np.c_[base, wall[u, i, j]]
    e, a, b, data = paths(d, now, past)
    index = np.full(wall.shape, -1)
    index[e, a, b] = np.arange(len(e))
    edge = index[u, i, j]
    assert (edge >= 0).all()
    # Static strafe probes control for proximity to a corner.
    probes = data[edge, :, :2, :].astype(float)
    corner = np.c_[base, probes[:, 3:].reshape(len(u), -1)]
    bank = dict(base=base, corner=corner)
    for mode, name in enumerate(["motion", "reverse", "peer"]):
        bank[name] = np.c_[corner, probes[:, mode].reshape(len(u), -1)]
    for col, name in enumerate(["responder", "killer", "joint"]):
        bank[name] = np.c_[corner, probes[:, 0, :, col]]
    return u, i, j, bank


def labels(d, x, age, stop, u, i, j):
    first = np.full(len(u), 99)
    for h, t in enumerate([8, 16, 24, 32]):
        rows = np.flatnonzero(stop > t)
        pose = x[rows, 2 + h]
        np.testing.assert_array_equal(pose[:, :, 5] > 0, x[rows, 1, :, 5] > 0)
        wall, fog = rays(d.iloc[rows].reset_index(drop=True), pose, (age[rows] + t) / 64)
        ready = np.zeros((len(d), 10, 10), bool)
        ready[rows] = wall & ~fog & (pose[:, :, 14, None] < 0.1)
        first[(first == 99) & ready[u, i, j]] = t
        print(t, (first == t).sum(), flush=True)
    assert (first[first < 99] < stop[u][first < 99]).all()
    return first


def cohort(*, poses=False):
    d, x, k, age, stop = load()
    # Exclude broken snapshots across all horizons for a common evaluation cohort.
    missing = np.zeros(len(k), bool)
    for h, t in enumerate((8, 16, 24, 32)):
        invalid = (stop > t) & ((x[:, 2 + h, :, 5] > 0) != (x[:, 1, :, 5] > 0)).any(1)
        print("invalid snapshot", t, invalid.sum(), flush=True)
        missing |= invalid
    d = d.loc[~missing].reset_index(drop=True)
    x, k, age, stop = (a[~missing] for a in (x, k, age, stop))
    u, i, j, bank = design(d, x[:, 0], x[:, 1], k, age)
    first = labels(d, x, age, stop, u, i, j)
    return d, (x if poses else x[:, 1]), k, age, stop, u, i, j, bank, first


def main():
    d, _, _, _, stop, u, _, _, bank, first = cohort()
    series = d.series.to_numpy()[u]
    g = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(g)
    samples = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", g % 5), ("maps", np.unique(d["map"].to_numpy()[u], return_inverse=True)[1])]:
        for horizon in (8, 16, 32):
            y = first <= horizon
            scores = {name: fit(z, y, fold, series) for name, z in bank.items()}
            for name, p in scores.items():
                ref = "base" if name in ("base", "corner") else "corner"
                err = (p - y) ** 2
                diff = err - (scores[ref] - y) ** 2
                total = np.bincount(g, weights=diff)
                lo, hi = np.quantile(total[samples].sum(1) / counts[samples].sum(1), [0.025, 0.975])
                for cutoff in (0.25, 0.5):
                    calls = p >= cutoff
                    rows.append(
                        dict(
                            split=split,
                            horizon=horizon,
                            model=name,
                            ref=ref,
                            n=len(u),
                            triggers=len(np.unique(u)),
                            events=y.sum(),
                            competing=((stop[u] <= horizon) & ~y).sum(),
                            expected=p.sum(),
                            brier=err.mean(),
                            delta=diff.mean(),
                            low=lo,
                            high=hi,
                            cutoff=cutoff,
                            calls=calls.sum(),
                            false=(calls & ~y).sum(),
                            expected_calls=p[calls].sum(),
                            quarter=(calls & y & (first >= 16)).sum(),
                            half=(calls & y & (first >= 32)).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "worldopenrisk16_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
