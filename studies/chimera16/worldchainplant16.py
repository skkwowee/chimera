"""Competing plant and elimination supervision at a preplant death. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldchainaux16 import OUT, evaluate, main, study, winner


def labels(d, now):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    t = d.kill_tick.to_numpy()
    end = d.round_end.to_numpy()
    plant = d.plant_tick.to_numpy()
    assert (plant > t).all()
    live = now[:, :, 5] > 0
    sentinel = 10**9
    out = np.full((len(d), 2), sentinel)
    for h, r in enumerate(d.kill_row):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, stamp, _, dst, _, kind, _ = log[lo:hi].T
        valid = (kind == 1) & (stamp > t[h]) & (stamp <= end[h]) & (dst >= 0) & (dst < 10)
        when = np.full(10, sentinel)
        np.minimum.at(when, dst[valid], stamp[valid])
        for team in (0, 1):
            alive = live[h] & (np.arange(10) // 5 == team)
            assert alive.any()
            out[h, team] = when[alive].max()
    return t, end, np.where(plant <= end, plant, sentinel), out.min(1)


def experiment(d, x, event, win, series, ids, sample, w, *, now):
    t, end, plant, wipe = labels(d, now)
    frames = []
    for horizon in (5, 10, 20):
        limit = t + 64 * horizon
        p = (plant <= limit) & (plant < wipe)
        e = (wipe <= limit) & (wipe < plant)
        tie = (plant == wipe) & (plant <= limit)
        other = (end <= limit) & ~(p | e | tie)
        label = p.astype(int) + 2 * e
        print(horizon, p.sum(), e.sum(), tie.sum(), other.sum(), flush=True)
        df = evaluate(d, x, label, win, series, ids, sample, w, return_scores=True)
        names = dict(chain="objective", first="either", second_shuffle="type_shuffle")
        for col in ["model", "ref"]:
            df[col] = df[col].replace(names)
        frames.append(
            df.assign(
                seconds=horizon,
                plants=p.sum(),
                eliminations=e.sum(),
                ties=tie.sum(),
                other_end=other.sum(),
                unresolved=(~(p | e | tie | other)).sum(),
            )
        )
    pd.concat(frames).to_csv(OUT / "worldchainplant16_scores.csv", index=False, float_format="%.10f")


def bridge(d, k, now, *args):
    return winner(d, k, now, *args, extension=partial(experiment, now=now))


if __name__ == "__main__":
    main(extension=partial(study, winner=bridge))
