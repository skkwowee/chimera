"""Current approach geometry and activity features for ten players.

Point each survivor at a waypoint up to 550 route units down a shortest
path. This spectator proxy for local direction may not be a walkable ray.
A second projection to the alternate plant region tests whether signs
are informative. Compare shifted teammate headings at the same poses.
All predictor inputs end at the cutoff. The movement labels live in
commitgrid16, in a separate file.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from leanexit16 import project
from pressmove16 import stimuli


def geometry(d, h, r):
    with np.load(OUT / "pressgrid-local.npz") as f:
        path = f["dist"][r, ..., 0].astype(float)
        nav = f["nav"][r, :, -1]
        live = f["live"][r]
        c = f["carrier"][r]
    x = h[r, -1]
    assert not x[:, :, 13].any()
    np.testing.assert_array_equal(live, x[:, :, 5] > 0)
    frame = d.iloc[r].reset_index(drop=True)

    def plan(slots):
        # leanexit16 projects its first five slots. Swap both sides
        # consistently for the second call.
        v = x[:, slots, :6]
        val = project(frame, v, nav[:, :, slots])
        return val[:, :, 2, :5, :3] - v[:, None, :5, :3]

    heading = np.concatenate([plan(np.arange(10)), plan((np.arange(10) + 5) % 10)], 2)
    norm = np.linalg.norm(heading, axis=3)
    assert (norm <= 550.01).all() and not ((norm > 0) & ~nav).any()
    direction = heading[..., :2] / np.linalg.norm(heading[..., :2], axis=3, keepdims=True).clip(min=1)
    peer = rotate(live)
    idx = np.arange(len(r))[:, None]
    yaw = np.deg2rad(x[:, :, 3])
    aim = np.stack([np.cos(yaw), np.sin(yaw)], axis=2)
    old = np.deg2rad(h[r, -3, :, 3])
    before = np.stack([np.cos(old), np.sin(old)], axis=2)
    vel = (x[:, :, :2] - h[r, -2, :, :2]) / 125
    vel /= np.linalg.norm(vel, axis=2, keepdims=True).clip(min=1)
    align = np.stack(
        [(direction * v[:, None]).sum(3) for v in (aim, aim[idx, peer], before, vel, vel[idx, peer])], axis=3
    )
    signals = stimuli(h, r)
    clock = d.seconds.to_numpy()[r]
    health = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    stride = np.linalg.norm(np.diff(h[r, -5:, :, :3], axis=1), axis=3).clip(0, 140) / 125
    current = path[:, :, -1]
    recent = np.stack([signals[:, :2].sum(1), signals[:, 2:].sum(1)], 1) * live[:, None, :, None]
    return dict(
        live=live,
        carrier=c,
        route=current,
        step=(-np.diff(path, axis=2) / 250).clip(-1, 1),
        align=align,
        norm=norm,
        peer=peer,
        signals=recent,
        clock=clock,
        health=health,
        gear=gear,
        stride=stride,
    )


def main():
    d, h, _, _ = development()
    r = np.flatnonzero(~h[:, -1, :, 13].any(1))
    n = len(load_forecasts()[0])
    g = geometry(d, h, r)
    for k, v in g.items():
        assert np.isfinite(v).all(), k
    np.savez(OUT / "commitpath-local.npz", r=r, **g)
    rows = []
    for split, mask in (("core", r < n), ("extra", r >= n)):
        for side, s in (("T", slice(0, 5)), ("CT", slice(5, 10))):
            seen = g["norm"][mask, :, s] > 0
            direction = g["align"][mask, :, s]
            rows.append(
                dict(
                    split=split,
                    side=side,
                    windows=mask.sum(),
                    live=g["live"][mask, s].sum(),
                    either=seen.any(1).sum(),
                    both=seen.all(1).sum(),
                    yaw_mean=direction[..., 0][seen].mean(),
                    peer_yaw_mean=direction[..., 1][seen].mean(),
                    motion_mean=direction[..., 3][seen].mean(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "commitpath.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
