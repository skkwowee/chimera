"""Gaining geometric coverage after an opening death. Development spectator only."""

import numpy as np
import pandas as pd
from gapcorner16 import paths
from worldopenrisk16 import OUT, degrees, fit, load, rays


def main(*, extension=None, project=False):
    d, x, k, age, stop = load()
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    dead = log[log[:, 5] == 1]
    first = dead[np.searchsorted(dead[:, 0], d.trigger_row), 1]
    take = (first == d.trigger_tick.to_numpy()) & ((x[:, 1, :, 5] > 0).sum(1) == 9)
    d = d.loc[take].reset_index(drop=True)
    x, k, age, stop = x[take], k[take], age[take], stop[take]
    n = len(d)
    assert n == 1749 and d.trigger_row.is_unique
    past, now = x[:, 0], x[:, 1]
    offsets = np.zeros((n, 10, 5, 3, 3), dtype=np.float32) if project else None
    e, a, b, probes = paths(d, now, past, offsets=offsets)
    vis, fog = rays(d, now, age / 64)
    clear = vis & ~fog
    group = e * 10 + b
    count = np.bincount(group, weights=clear[e, a, b], minlength=n * 10)
    assert (count >= 2).sum() == 119
    new = np.full(len(e), 99)
    lost = np.full(n * 10, 99)
    for h, t in enumerate((8, 16, 24, 32)):
        use = stop > t
        pose = x[use, h + 2]
        np.testing.assert_array_equal(pose[:, :, 5] > 0, now[use, :, 5] > 0)
        wall, smoke = rays(d.loc[use].reset_index(drop=True), pose, (age[use] + t) / 64)
        future = np.zeros_like(clear)
        future[use] = wall & ~smoke
        gain = ~clear[e, a, b] & future[e, a, b]
        new[gain & (new == 99)] = t
        drop = use[e] & clear[e, a, b] & ~future[e, a, b]
        np.minimum.at(lost, group[drop], t)
    eligible = ~clear[e, a, b]
    initial = count[group] == 1
    gain = (new < 99) & initial
    print(
        "blocked, new, supported, gap, switch, overlap",
        eligible.sum(),
        (new < 99).sum(),
        gain.sum(),
        (gain & (lost[group] < new)).sum(),
        (gain & (lost[group] == new)).sum(),
        (gain & (lost[group] > new)).sum(),
    )
    aim = np.exp(-degrees(now) / 16)
    dist = np.linalg.norm(now[e, a, :3] - now[e, b, :3], axis=1)
    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2).clip(0, 70) / 70
    base = np.c_[
        np.ones(len(e)),
        a == k[e],
        b == k[e],
        np.exp(-dist / 600),
        aim[e, a, b],
        aim[e, b, a],
        vis[e, a, b],
        fog[e, a, b],
        speed[e, a],
        speed[e, b],
        now[e, a, 14].clip(0, 2),
        count[group],
        probes[:, 3:, :2].reshape(len(e), -1),
    ]
    if extension is not None:
        return extension(
            d, now, age, k, stop, e, a, b, eligible, new, base, probes, **({"offsets": offsets} if project else {})
        )
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rows = []
    for cohort, mask in [("blocked", eligible), ("support", eligible & initial)]:
        g = e[mask]
        y = new[mask] < 99
        mass = np.bincount(ids[g], minlength=ids.max() + 1)
        for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
            for name, mode in [("static", None), ("motion", 0), ("reverse", 1), ("peer", 2)]:
                z = base[mask] if mode is None else np.c_[base[mask], probes[mask, mode, :2].reshape(len(g), -1)]
                p = fit(z, y, fold[g], series[g])
                loss = (p - y) ** 2
                if mode is None:
                    ref = loss
                sums = np.bincount(ids[g], weights=loss - ref, minlength=len(mass))
                lo, hi = np.quantile(sums[sample].sum(1) / mass[sample].sum(1), [0.025, 0.975])
                call = p >= 0.3
                rows.append(
                    dict(
                        cohort=cohort,
                        split=split,
                        model=name,
                        pairs=len(g),
                        rounds=len(np.unique(g)),
                        gains=y.sum(),
                        gap=(gain & (lost[group] < new)).sum(),
                        switch=(gain & (lost[group] == new)).sum(),
                        overlap=(gain & (lost[group] > new)).sum(),
                        brier=loss.mean(),
                        delta=(loss - ref).mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        expected=p[call].sum(),
                        hits=y[call].sum(),
                        false=(~y[call]).sum(),
                        quarter=(y & call & (new[mask] >= 16)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldopenhandoff16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
