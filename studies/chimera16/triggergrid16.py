"""Symmetric pair features for WHEN and WHO, development preplant only.

Raw frame records run strictly through the cutoff. Form engagement
opportunities by multiplying readiness, aim, fragility, near-term
clearance and recent shot intensity. Use team averages and sorted
opportunities without inserting any later shot, damage or kill.
"""

import numpy as np
import pandas as pd
from cascadepath16 import design as graph
from commitjoint16 import data
from edgepick16 import pool, sides
from edgepick16 import read as board
from firstrike16 import I, J
from history16 import OUT, development
from reticleboard16 import alignment, clocks
from volleygrid16 import read
from volleypath16 import features

EDGES = [32, 64, 160, 321]


def read_grid():
    with np.load(OUT / "triggergrid-local.npz") as f:
        return dict(f)


def bins(t):
    return np.searchsorted(EDGES, t["lead"], side="right")


def main():
    d, h, _, _ = development()
    t = read()
    r = t["r"]
    g, _ = data()
    z, _ = board()
    np.testing.assert_array_equal(g["r"], r)
    np.testing.assert_array_equal(z["r"], r)
    with np.load(OUT / "reticleraw-local.npz") as f:
        raw = f["x"]
        np.testing.assert_array_equal(f["r"], r)
    x = z["state"]
    valid = z["valid"]
    live = g["live"]
    now = raw[:, -1]
    recent = raw[:, -3]
    now = np.nan_to_num(now)
    fresh = np.where(np.isfinite(recent[:, :, -1:]), recent, now)
    delay = clocks(raw[:, -1])
    np.testing.assert_array_equal(live, now[:, :, -1] > 0)
    assert np.isfinite(delay[live]).all()
    wait = np.nan_to_num(delay)
    accuracy = 1 / (1 + 20 * now[:, :, 2].clip(0, 1))
    ready = x[:, :, 16]
    near = x[:, :, 0]
    sight = x[:, :, 9]
    face = x[:, :, 2]
    speed = np.linalg.norm(now[:, :, 14:16] - fresh[:, :, 14:16], axis=2) * 32
    steady = np.exp(-speed / 80)
    fire = np.load(OUT / "fireclock-local.npz")["age"][r]
    age = np.where(fire >= 0, fire, 1000)
    acuity = (0.2 + 0.8 * accuracy) * (0.3 + 0.7 * steady)
    clear = np.maximum(z["side"][:, :, :2].max(2), z["forward"][:, :, 0])
    opening = np.maximum(sight, clear)
    aim, exact = alignment(now)
    previous, _ = alignment(np.nan_to_num(fresh))
    held = ready * np.exp(-wait[:, I] / 16)
    opportunity = valid * (0.15 + 0.85 * face) * (0.20 + 0.8 * held) * (0.10 + 0.55 * opening + 0.35 * near)
    precise = exact * sight * held
    fire_now = np.exp(-age[:, I] / 10)
    value = opportunity * (1.5 - 0.5 * x[:, :, 19]) * (0.4 + 0.6 * acuity[:, I])

    def pair(*cols):
        bank = np.stack(cols, axis=2).astype("f")
        a, b = sides(bank * valid[:, :, None])
        return (a + b).astype("f")

    info = pool(z)
    base = np.concatenate([info[k] for k in ["base", "velocity", "side"]], axis=2)
    contact = pair(
        aim,
        exact,
        aim * previous,
        exact * opening,
        precise,
        aim * sight,
        aim * clear,
        face * near * ready,
        x[:, :, 19],
        x[:, :, 20],
        ready * steady[:, I],
        x[:, :, 9] * x[:, :, 19],
        x[:, :, 18] * near,
        x[:, :, 24] * near,
    )
    timing = pair(
        held,
        ready * (wait[:, I] > 8),
        ready * fire_now,
        fire_now * near,
        accuracy[:, I] * ready,
        held * face,
        held * aim,
        held * sight,
        held * clear,
        held * fire_now,
        held * opening * acuity[:, I],
        opportunity,
        opportunity * fire_now,
        value,
    )

    def aggregate(u):
        best = u.max(1)
        total = u.sum(1)
        order = np.sort(u, axis=1)
        return np.stack([best, total, order[:, -2]], axis=1)

    x0 = features(graph(d, h, z), "live")[1]
    extra = np.concatenate(
        [
            aggregate(q)
            for q in [
                aim * valid,
                exact * valid,
                precise,
                held * opening,
                held * fire_now,
                held * near,
                aim * previous * valid,
                face * opening * ready,
                opportunity,
                value,
                fire_now * aim * valid,
                fire_now * near,
                sight * fire_now,
                opening * (1 - x[:, :, 19]) * ready,
            ]
        ],
        axis=1,
    )
    squad = np.stack(
        [
            live * wait.clip(0, 32) / 32,
            live * steady,
            live * accuracy,
            live * np.exp(-age / 10),
            live * (now[:, :, 1] > 1),
            live * (now[:, :, 10] > 0),
        ],
        axis=2,
    )
    clock = np.c_[x0, np.log1p(5 * extra), squad.sum(1)]
    v = sides(valid)[0]
    wrong = 5 * g["peer"][:, I[:25]] + g["peer"][:, J[:25]] % 5
    rows = np.arange(len(r))[:, None]
    assert v[rows, wrong][v].all()
    spatial = np.concatenate([contact, timing], axis=2)
    swapped = spatial[rows, wrong]
    np.testing.assert_allclose(
        (swapped * v[:, :, None]).sum(1, dtype=float), (spatial * v[:, :, None]).sum(1, dtype=float), atol=1e-9
    )
    assert np.isfinite(clock).all()
    np.savez(
        OUT / "triggergrid-local.npz",
        r=r,
        valid=v,
        base=base,
        contact=contact,
        timing=timing,
        wrong=swapped,
        basic=x0,
        clock=clock,
    )
    bucket = bins(t)
    summary = []
    for k, name in enumerate(["1-31", "32-63", "64-159", "160-320", "none"]):
        sel = bucket == k
        summary.append(
            dict(
                interval=name,
                n=sel.sum(),
                rate=sel.mean(),
                sight=sight[sel].any(1).mean(),
                max_precision=precise[sel].max(1).mean(),
                max_potential=value[sel].max(1).mean(),
                links=v[sel].sum(),
            )
        )
    df = pd.DataFrame(summary)
    df.to_csv(OUT / "triggergrid.csv", index=False)
    print(df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
