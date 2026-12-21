"""First personal firearm exchange for every living player at every preplant pause.

An exchange is weapon damage between opponents, either direction.
The first tick for a given player is independent of round-wide order.
Split ties equally. Keep clocks on which a player dies, a round ends
or no such exchange occurs. The choice set is five opposing slots and
two directions. The same hit can be first for both people. All features
stop at the pause. Historical pose controls replace only current facing.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from firstrike16 import I, J
from gapfresh16 import rotate
from history16 import OUT, development
from reticleevent16 import data

BACK = 5 * J + I % 5
np.testing.assert_array_equal(I[BACK], J)


def load():
    with np.load(OUT / "prismboard-local.npz") as f:
        return dict(f)


def labels(z, dt=192):
    times = z["time"]
    lead = times.min(1)
    win = (times == lead[:, None]) & (lead[:, None] <= dt)
    y = win / win.sum(1, keepdims=True).clip(min=1)
    return np.c_[y, lead > dt]


def main():
    d, h = development()[:2]
    t = data()
    r = t["r"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        s = f["state"]
        cue = f["cue"]
        valid = f["valid"]
        forward = f["forward"]
        reverse = f["reverse"]
        lateral = f["side"]
    x = h[r, -1]
    live = x[:, :, 5] > 0
    row, owner = np.where(live)

    def pair(a):
        return a.reshape(len(r), 10, 5)[row, owner]

    def matrix(*args):
        return np.stack([pair(v) for v in args], axis=2).astype("f")

    wanted = pair(valid)
    assert wanted.any(1).all()
    wall = s[:, :, 13]
    sight = s[:, :, 9]
    ready = s[:, :, 16]
    near = s[:, :, 0]
    base = matrix(
        near, near**2, wall, wall[:, BACK], s[:, :, 15], s[:, :, 19], s[:, :, 21], s[:, :, 23], s[:, :, 17], s[:, :, 25]
    )
    speed = matrix(
        forward[:, :, 0], forward[:, :, 1], forward[:, :, 5], forward[:, :, 6], lateral[:, :, 0], lateral[:, :, 1]
    )
    back = matrix(
        reverse[:, :, 0], reverse[:, :, 1], reverse[:, :, 5], reverse[:, :, 6], lateral[:, :, 0], lateral[:, :, 1]
    )

    def faces(mode):
        u = x.copy()
        if mode == "prior":
            u[:, :, 3:5] = h[r, -2, :, 3:5]
        if mode == "swap":
            u[:, :, 3:5] = x[np.arange(len(r))[:, None], rotate(live), 3:5]
        ang = degrees(u)[:, I, J]
        aim = np.exp(-ang / 14) * valid
        precise = np.exp(-ang / 4) * valid

        def rank(v):
            a = pair(v)
            share = a / (0.2 + a.sum(1, keepdims=True))
            return a, share

        clear = wall * (1 - s[:, :, 15]) * (1 - s[:, :, 24])
        risk = clear * aim * ready
        projected = aim * (forward[:, :, 1] + lateral[:, :, 0]) * 0.5
        gap = matrix(
            aim,
            aim[:, BACK],
            aim * aim[:, BACK],
            aim * near,
            aim[:, BACK] * near,
            precise,
            precise[:, BACK],
            risk,
            risk[:, BACK],
            projected,
            projected[:, BACK],
        )
        return np.concatenate(
            [gap, np.stack([rank(v)[1] for v in [aim, aim[:, BACK], risk, risk[:, BACK]]], 2)], axis=2
        )

    hand = matrix(*(cue[:, :, k] for k in range(10)))
    pose = faces("now")
    prior = faces("prior")
    swap = faces("swap")
    own = matrix(s[:, :, 18], s[:, :, 20], s[:, :, 22], s[:, :, 16], s[:, :, 24], s[:, :, 26])
    self_state = np.c_[own.max(1), wanted.sum(1) / 5, d.seconds.to_numpy()[r[row]] / 100]
    aim = matrix(
        sight, sight[:, BACK], sight * ready, (sight * ready)[:, BACK], s[:, :, 2] * sight, s[:, :, 3] * sight[:, BACK]
    )
    time = np.c_[pair(t["hurt"]), pair(t["hurt"][:, BACK])]
    assert (time > 0).all() and not ((time <= 320) & ~np.tile(wanted, (1, 2))).any()
    z = dict(
        r=r,
        row=row,
        owner=owner,
        valid=wanted,
        time=time,
        base=base,
        motion=speed,
        reverse=back,
        pose=pose,
        prior=prior,
        swap=swap,
        cue=hand,
        aim=aim,
        state=self_state,
    )
    out = []
    for dt in [32, 64, 128, 192, 320]:
        y = labels(z, dt)
        a, b = y[:, :5], y[:, 5:10]
        ns = (a + b).sum(1)
        np.testing.assert_allclose(y.sum(1), 1)
        out.append(
            dict(
                ticks=dt,
                pauses=len(r),
                players=len(row),
                active=(ns > 0).sum(),
                outgoing=a.sum(),
                incoming=b.sum(),
                tied=((y > 0).sum(1) > 1).sum(),
                multiple=((wanted.sum(1) >= 2) & (ns > 0)).sum(),
                multiple_seen=((aim[:, :, 0].sum(1) >= 2) & (ns > 0)).sum(),
            )
        )
    np.savez(OUT / "prismboard-local.npz", **z)
    frame = pd.DataFrame(out)
    frame.to_csv(OUT / "prismboard.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
