"""Measure prior explosions near the portion of a sightline inside smoke."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from perception16 import channels
from smokeage16 import ages


def gap(x, a, b, xyz, blast):
    eye = x[a, :3].astype(float)
    body = x[b, :3].astype(float)
    eye[:, 2] += 64 - 18 * x[a, 11]
    body[:, 2] += 45 - 14 * x[b, 11]
    ray = body - eye
    scale = np.array([144, 144, 100])
    unit = ray / scale
    offset = (np.asarray(xyz) + [0, 0, 60] - eye) / scale
    norm = (unit**2).sum(1).clip(min=1e-15)
    center = (offset * unit).sum(1) / norm
    radius = np.sqrt(((1 - ((offset - center[:, None] * unit) ** 2).sum(1)) / norm).clip(min=0))
    pos = ((blast - eye) * ray).sum(1) / (ray**2).sum(1).clip(min=1e-15)
    pos = np.clip(pos, center - radius, center + radius).clip(0, 1)
    return np.linalg.norm(eye + pos[:, None] * ray - blast, axis=1)


def main():
    dummy = np.zeros((10, 14))
    dummy[1, 0] = 1000
    assert gap(dummy, [0], [1], [500, 0, 0], [500, 0, 55])[0] < 2
    assert gap(dummy, [0], [1], [500, 0, 0], [100, 0, 60])[0] > 250
    d, h, _, _ = development()
    dev = d
    n = len(dev)
    info = channels(h, True)
    x = h[:n, -1]
    recent = {}
    for (series, demo), ix in dev.groupby(["series", "demo"]).indices.items():
        he = np.load(OUT / "blast_local" / f"{series}_{demo}.npy")
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as cache:
            starts = cache["rounds"][dev["round"].to_numpy()[ix] - 1, 0]
        for r, start in zip(ix, starts, strict=True):
            now = start + dev.seconds.iloc[r] * 64
            recent[r] = he[(he[:, 0] >= max(start, now - 256)) & (he[:, 0] <= now)]
    delay = np.full((n, 10, 10), 999)
    distance = np.full_like(delay, np.inf, dtype=float)
    recent_gap = np.full_like(distance, np.inf)

    def visit(r, t, tick, xyz, mask):
        a, b = np.where(mask)
        for when, *point in recent[r]:
            if when < tick or np.linalg.norm(np.asarray(xyz) + [0, 0, 60] - point) > 300:
                continue
            u = gap(x[r], a, b, xyz, point)
            if t - when <= 128 and np.linalg.norm(np.asarray(xyz) + [0, 0, 60] - point) <= 244:
                recent_gap[r, a, b] = np.minimum(recent_gap[r, a, b], u)
            take = u < distance[r, a, b]
            distance[r, a[take], b[take]] = u[take]
            delay[r, a[take], b[take]] = t - when

    count, age = ages(dev, x, visit)
    np.testing.assert_array_equal(count > 0, info["smoke"][:n, -1])
    assert (recent_gap <= 100).any() and ((recent_gap > 100) & np.isfinite(recent_gap)).any()
    np.savez(OUT / "blastgeom-local.npz", count=count, age=age, delay=delay, distance=distance, recent_gap=recent_gap)
    dev = load_forecasts()[0]
    n = len(dev)
    count, age, delay, distance = (v[:n] for v in (count, age, delay, distance))
    side = np.arange(10) // 5
    active = (count == 1) & (side[:, None] != side)
    available = active & info["available"][:n, -1] & (info["flash"][:n, -1, :, None] <= 0)
    dmg = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    spots = np.load(OUT / "spots-local.npy", mmap_mode="r")[:n, -1]
    rows = []
    for scope, mask in (("all", active), ("available", available), ("middle", available & (age >= 64) & (age < 1152))):
        for label, subset in (
            ("none", delay == 999),
            ("off", (distance > 100) & (delay <= 128)),
            ("near", (distance <= 100) & (delay <= 128)),
            ("older", (distance <= 100) & (delay > 128)),
            ("near_half", (distance <= 100) & (delay <= 32)),
        ):
            r, a, b = np.where(mask & subset)
            hit = dmg[r, a, b]
            rows.append(
                dict(
                    scope=scope,
                    blast=label,
                    pairs=len(r),
                    windows=len(np.unique(r)),
                    series=dev.series.iloc[r].nunique(),
                    spot=spots[r, a, b].sum(),
                    damage=((hit > 0) & (hit <= 64)).sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "blastray.csv", index=False)


if __name__ == "__main__":
    main()
