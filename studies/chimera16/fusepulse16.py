"""Player cues through each forecast clock and separate three-second labels.

Use a smooth distance weight at each step or firearm emission. This is
only estimated proximity to a demo event. Clip after a short round and
retain the last observed HP over missing frames. Motion labels require
a living player when the threshold is reached.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fuseclock16 import rounds
from gaprecovery16 import geometry
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays


def recent(x, e, t):
    # The two complete seconds ending at this tick. Oldest half-second first.
    steps = e[t - 127 : t + 1][:, :, [4, 6]]
    frame = x[t - 127 : t + 1]
    hit = (x[t - 128 : t, :, 0] > frame[:, :, 0]) & (x[t - 128 : t, :, 0] > 0)
    stats = np.concatenate([steps, hit[..., None]], axis=2)
    own = stats.reshape(4, 32, 10, 3).sum(1)
    z = frame[:, :, 2:5]
    dist = np.linalg.norm(z[:, :, None] - z[:, None], axis=3)
    active = frame[:, :, 0] > 0
    team = np.arange(10) // 5
    enemy = (team[:, None] != team) & active[:, None, :]
    weight = enemy * np.exp(-dist / 800)
    local = (weight @ steps.astype(float)).reshape(4, 32, 10, 2).sum(1)
    pool = (enemy.astype(float) @ steps.astype(float)).reshape(4, 32, 10, 2).sum(1)
    return own, local, pool


def targets(x, e, t, bomb):
    v = x[t + 1 : t + 193]
    alive = v[:, :, 0] > 0
    live = x[t, :, 0] > 0
    dead = live & ~alive[-1]
    hurt = live & (v[-1, :, 0] < x[t, :, 0])
    shot = e[t + 1 : t + 193, :, 4].any(0) & live
    distance = np.linalg.norm(v[:, :, 2:5] - bomb, axis=2)
    gap = np.linalg.norm(x[t, :, 2:5] - bomb, axis=1) - distance
    close = ((gap >= 200) & alive).any(0) & live
    leave = ((gap <= -200) & alive).any(0) & live
    return np.stack([dead, hurt, shot, close, leave], axis=1)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "fuseupdate-local.npz") as z:
        r, tick, age, x, clock = [z[k] for k in ("r", "tick", "age", "x", "clock")]
        np.testing.assert_array_equal(z["lags"], [128, 64, 32, 16, 0])
    live = x[:, -1, :, 5] > 0
    # Missing histories imply zero displacement to the current pose.
    missing = (x[..., 5] == 0) & live[:, None]
    x[missing] = np.broadcast_to(x[:, -1:], x.shape)[missing]
    bomb = np.empty((len(r), 3))
    cues = np.empty((len(r), 4, 10, 7))
    future = np.empty((len(r), 10, 5), bool)
    seen = np.zeros(len(r), bool)
    for key, start, marker, a, e in rounds(d):
        # Only forward carry, including over a missing clock immediately before a sample.
        holes = np.flatnonzero((a == 0).all((1, 2)))
        for k in holes:
            assert k > 0
            a[k] = a[k - 1]
        for i in np.flatnonzero(r == key):
            t = int(age[i] * 64)
            assert start + t == tick[i] and t < len(a) - 1
            np.testing.assert_array_equal(a[t, :, 0], x[i, -1, :, 5])
            np.testing.assert_allclose(a[t, live[i], 2:5], x[i, -1, live[i], :3], atol=0.01)
            bomb[i] = marker
            cues[i] = np.concatenate(recent(a, e, t), axis=2)
            future[i] = targets(a, e, t, marker)
            seen[i] = True
    assert seen.all() and not future[~live].any()
    line, route, _ = geometry(d, r, x[..., :3], bomb)
    frame = d.iloc[r].reset_index(drop=True)
    wall, smoke = rays(frame, x[:, -1], clock)
    angle = degrees(x[:, -1])
    np.savez_compressed(
        OUT / "fusepulse-local.npz",
        r=r,
        tick=tick,
        age=age,
        x=x,
        live=live,
        bomb=bomb,
        cues=cues,
        line=line,
        route=route,
        wall=wall,
        smoke=smoke,
        angle=angle,
    )
    np.savez_compressed(OUT / "fusepulse-labels-local.npz", r=r, tick=tick, future=future)
    rows = []
    for split, use in (("core", r < n), ("extra", r >= n)):
        for age_now in np.unique(age):
            m = use & (age == age_now)
            rows.append(
                dict(
                    split=split,
                    age=age_now,
                    n=m.sum(),
                    players=live[m].sum(),
                    fired=cues[m, ..., 0].sum(),
                    steps=cues[m, ..., 1].sum(),
                    loss=cues[m, ..., 2].sum(),
                    opposing_ray=wall[m, :5, 5:].any((1, 2)).sum(),
                    blocked=(wall & smoke)[m, :5, 5:].any((1, 2)).sum(),
                    **dict(zip(["death", "hurt", "shoot", "close", "leave"], future[m].sum((0, 1)), strict=True)),
                )
            )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "fusepulse.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
