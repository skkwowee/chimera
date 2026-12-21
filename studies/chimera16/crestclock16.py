"""Align eight historical step bins with nine half-second pose samples.

Pose 8 is the pause. Bin 7 contains events in (pose 7, pose 8].
The latest event lag is relative to that bin's right endpoint.
Check all possible tick lags, and independently re-read player_sound
from two development demos at each of the four historical cutoffs.
"""

import numpy as np
import pandas as pd


def step_bin(frame):
    k = np.asarray(frame)
    if not np.issubdtype(k.dtype, np.integer) or np.any((k < 1) | (k > 8)):
        raise ValueError("The step endpoint must be a pose index from one to eight")
    return k - 1


def main():
    from fireclock16 import OUT, DemoParser, development, rounds, sources

    lag = np.arange(256)
    frame = 8 - lag // 32
    np.testing.assert_array_equal((7 - step_bin(frame)) * 32 + lag % 32, lag)
    for k in range(1, 9):
        ticks = np.flatnonzero(step_bin(frame) == k - 1)
        age = ticks - (8 - k) * 32
        np.testing.assert_array_equal(age, np.arange(32))
    for k in (0, 9, -1):
        try:
            step_bin(k)
        except ValueError:
            continue
        raise AssertionError(k)
    d = development()[0]
    key = d.series.astype(str) + "/" + d.demo
    with np.load(OUT / "demosound-local.npz") as f:
        step = f["events"][:, :, :, 1]
    assert step.shape == (len(d), 8, 10, 6)
    rows = []
    checked = set()
    for path, name in sources():
        idx = np.flatnonzero(key == name)
        if not len(idx) or not path.exists() or not step[idx, :, :, 0].any():
            continue
        mapname = d.iloc[idx[0]]["map"]
        if mapname in checked:
            continue
        parser = DemoParser(str(path))
        times = rounds(parser)
        raw = parser.parse_event("player_sound", player=["X", "Y", "Z"]).drop_duplicates(
            ["tick", "user_steamid", "step"], keep="last"
        )
        events = raw.loc[raw.step.astype(bool), "tick"].to_numpy()
        f = d.iloc[idx]
        bounds = np.array(times)[f["round"].to_numpy() - 1]
        for k in (4, 5, 6, 7):
            cutoff = bounds[:, 0] + 64 * f.seconds.to_numpy() - (8 - k) * 32
            valid = (events >= bounds[:, 0, None]) & (events <= bounds[:, 1, None])
            age = cutoff[:, None] - events
            eligible = valid & (age >= 0) & (age < 32)
            count = eligible.sum(1)
            delay = np.where(eligible, age, 32).min(1)
            sample = step[idx, step_bin(k)]
            np.testing.assert_array_equal(count, sample[:, :, 0].sum(1))
            np.testing.assert_array_equal(delay, np.where(sample[:, :, 0] > 0, sample[:, :, 1], 32).min(1))
            misplaced = step[idx, k]
            rows.append(
                dict(
                    map=mapname,
                    endpoint=k,
                    n=len(idx),
                    events=count.sum(),
                    occupied=(count > 0).sum(),
                    next_bin_events=misplaced[:, :, 0].sum(),
                    different_counts=(count != misplaced[:, :, 0].sum(1)).sum(),
                )
            )
        checked.add(mapname)
        if len(checked) == 2:
            break
    assert len(checked) == 2
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "crestclock.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
