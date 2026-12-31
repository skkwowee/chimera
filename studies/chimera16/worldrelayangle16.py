"""Separate shared bearings from aim toward a screened helper. Development only."""

import numpy as np
import pandas as pd
from worldrelayfinish16 import damage
from worldrelayline16 import OUT, degrees, edges, fit, observations, rays, read


def dot(a, b):
    return (a * b).sum(1)


def angle(a, b):
    return np.rad2deg(np.arccos(dot(a, b).clip(-1, 1)))


def main(history=None, prefix="worldrelayangle16"):
    parts = [observations(race=True, reverse=v, project=edges)[1] for v in (False, True)]
    d = pd.concat([f for f, _ in parts], ignore_index=True)
    x = np.vstack([o["both"] for _, o in parts])
    z = read()
    src, rows, idx = np.unique(d.source_row, return_index=True, return_inverse=True)
    now = z["x"][src][:, z["off"] == 32][:, 0]
    clock = (z["tick"][src] + 32 - z["start"][src]) / 64
    wall, screen = rays(d.iloc[rows].reset_index(drop=True), now, clock)
    i, j = d.helper.to_numpy(), d.target.to_numpy()
    k = (z["i"][src] + z["j"][src])[idx] - j
    assert ((k != i) & (k // 5 == i // 5) & (k // 5 != j // 5)).all()
    eye = now[idx, j, :3].astype(float)
    eye[:, 2] += 64 - 18 * now[idx, j, 11]

    def bearing(slot):
        v = now[idx, slot, :3].astype(float) - eye
        v[:, 2] += 45 - 14 * now[idx, slot, 11]
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    helper, focal = bearing(i), bearing(k)
    yaw, pitch = np.deg2rad(now[idx, j, 3:5].astype(float)).T
    aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    mirror = 2 * dot(aim, focal)[:, None] * focal - aim
    np.testing.assert_allclose(dot(mirror, focal), dot(aim, focal), atol=1e-10)
    sep = angle(helper, focal)
    a, b, c = angle(aim, helper), angle(aim, focal), angle(mirror, helper)
    np.testing.assert_allclose(a, degrees(now)[idx, j, i], atol=0.05)
    # Remove raw opponent-to-helper aim from the inherited design.
    np.testing.assert_allclose(x[:, -7], np.exp(-degrees(now)[idx, j, i] / 16), atol=1e-6)
    ready = now[idx, j, 14] < 0.1
    reverse = wall[idx, j, i] & ~screen[idx, j, i] & ready
    base = np.c_[np.delete(x, -7, axis=1), ready, reverse, np.exp(-b / 16), ready & (b <= 10)]
    geom = np.c_[base, np.exp(-sep / 16), sep <= 10]

    def add(err):
        return np.c_[geom, ready * np.exp(-err / 16), ready & (err <= 10)]

    opts = dict(base=base, geometry=geom, actual=add(a), mirror=add(c))
    named, incoming, _ = damage(d, unique=True)
    late = np.minimum(d.help_tick, d.counter_tick).to_numpy() > 16
    hit, back = named & late, incoming & late
    assert (len(d), hit.sum(), back.sum()) == (8910, 73, 28)
    group = np.select(
        [~ready, (a <= 10) & (b <= 10), a <= 10, b <= 10], ["flash", "both", "helper", "focal"], default="neither"
    )
    comparisons = [("geometry", "base"), ("actual", "geometry"), ("actual", "mirror")]
    if history is not None:
        opts, group, comparisons = history(d, z, src, rows, idx, i, j, k, helper, focal, a, b, ready, opts["actual"])
    summary = (
        pd.DataFrame(dict(group=group, n=1, close=sep <= 10, hit=hit, back=back, reverse=reverse))
        .groupby("group")
        .sum()
    )
    print(summary, flush=True)
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    scores = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, y in [("helper", hit), ("opponent", back)]:
            pred = {k: fit(x, y.astype(float), None, series, masks=masks, sample_weight=wt) for k, x in opts.items()}
            for test, ref in comparisons:
                loss = (pred[test] - y) ** 2
                baseline = (pred[ref] - y) ** 2
                delta = np.bincount(series, weights=wt * (loss - baseline))
                low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                scores.append(
                    dict(
                        split=split,
                        task=task,
                        model=test,
                        ref=ref,
                        brier=np.average(loss, weights=wt),
                        reference=np.average(baseline, weights=wt),
                        delta=np.average(loss - baseline, weights=wt),
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(scores).to_csv(OUT / f"{prefix}_scores.csv", index=False)
    summary.to_csv(OUT / f"{prefix}_groups.csv")


if __name__ == "__main__":
    main()
