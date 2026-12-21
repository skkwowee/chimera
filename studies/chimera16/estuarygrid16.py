"""Transfer ten-player pressure features to regular development preplant clocks.

Use the same rows as passagevalue16. No selected shooter or victim.
Raw motion uses the most recent available pose at or before -8 ticks.
Earlier poses use nearest older equipment, smoke is frozen at each
probe origin and the flash proxy checks for a new report within the
last two half-second intervals. Steps and gunfire are demo emissions.
Only past events enter features. Later deaths are scoring labels.
"""

import numpy as np
import pandas as pd
from deltagrid16 import OPP, events, motion
from history16 import DEST, OUT, development
from passagegrid16 import read as grid
from reefhelp16 import flash
from rippleaway16 import sight

FILE = OUT / "estuarygrid-local.npz"


def read():
    with np.load(FILE) as f:
        return dict(f)


def main():
    d, h = development()[:2]
    r = grid()["r"]
    assert len(r) == 24968 and not h[r, -1, :, 13].any()
    start = np.zeros(len(d), int)
    stop = start.copy()
    for name, index in d.groupby(d.series.astype(str) + "/" + d.demo).indices.items():
        with np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz")) as f:
            start[index], stop[index] = f["rounds"][d["round"].to_numpy()[index] - 1].T
    tick = start[r] + 64 * d.seconds.to_numpy(int)[r]
    first = d.groupby(["series", "demo", "round"]).series.transform(lambda s: s.index.min()).to_numpy()[r]
    assert (start[first] == start[r]).all() and (tick <= stop[r]).all()
    x = np.zeros((len(r), 6, 10, 15), "f")
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    inv = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r]
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[r]
    for k, lag in enumerate([64, 32, 16, 16, 8, 0]):
        prior = -1 - (lag + 31) // 32
        x[:, k, :, :6] = poses[:, -1 - lag // 8]
        x[:, k, :, 6:8] = h[r, prior, :, 6:8]
        x[:, k, :, 8:10] = np.maximum(inv[:, prior, :, 1:], 0)
        x[:, k, :, 10] = obs[:, prior, :, 2]
        x[:, k, :, 11] = h[r, prior, :, 11]
        x[:, k, :, 12] = obs[:, prior, :, 3]
        x[:, k, :, 13] = h[r, prior, :, 13]
        x[:, k, :, 14] = obs[:, prior, :, 1]
    # Only the -32 and -64 reports are exact prior flash samples.
    # A new report has to cover the full 32-tick sampling interval.
    x[:, -1, :, 14] *= x[:, -1, :, 14] > 0.5
    live = x[:, -1, :, 5] > 0
    np.testing.assert_array_equal(x[:, -1, :, 5], h[r, -1, :, 5])
    assert not (live[:, None, :] & (x[:, :, :, 5] <= 0)).any()
    z = dict(r=first, tick=tick, start=start[r], remaining=stop[r] - tick, x=x, live=live)
    z.update(events(z))
    z.update(row=r)
    print(len(r), live.sum(), flush=True)
    with np.load(OUT / "fireclock-local.npz") as f:
        np.testing.assert_array_equal(z["emit"][:, :, :, 0], f["counts"][r, -2:])
    with np.load(OUT / "demosound-local.npz") as f:
        # The sound archive keeps one message per emitter and tick.
        unique = f["events"][r, -2:, :, 1, 0].astype(np.int16)
        raw = z["emit"][:, :, :, 1].copy()
        np.testing.assert_array_equal(raw > 0, unique > 0)
        assert (raw >= unique).all()
        z["emit"][:, :, :, 1] = unique
    z.update(sight(d, z))
    z["line"] = motion(d, z)
    possible = live[:, :, None] & live[:, None, :] & OPP
    assert not (z["line"] * ~possible[:, None]).any()
    now = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    rows = []
    for scope, ids in d.iloc[r].groupby("map").indices.items():
        v = now[ids]
        opened = z["line"][ids, :2].max(1) > 0
        rows.append(
            dict(
                arena=scope,
                clocks=len(ids),
                live=live[ids].sum(),
                lines=v.sum(),
                new=(~v & opened).sum(),
                shots=z["emit"][ids, :, :, 0].sum(),
                steps=unique[ids].sum(),
                duplicate_steps=(raw[ids] - unique[ids]).sum(),
                deaths=(z["died"][ids] <= 128).sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "estuarygrid.csv", index=False)
    np.savez(FILE, **z)


if __name__ == "__main__":
    main()
