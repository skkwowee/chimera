"""Audit future defusing labels at every 8-tick phase on development windows.

Only postplant windows with nobody defusing at forecast are eligible. Each
episode is a contiguous run for one CT within ticks +1 through +320. Flag
lengths ending at a round or forecast boundary are right-censored. A death
on the next tick is counted separately from other observed terminations.
All endpoint data are label audit inputs only, never forecast features.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def round_limits(dev):
    # Reuse the freeze-end and round-end ticks cached by smokerays16.py.
    names = dev.series.astype(str) + "/" + dev.demo
    limits = np.zeros(len(dev), dtype=int)
    for name in names.unique():
        i = np.flatnonzero(names == name)
        with np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz")) as f:
            start, end = f["rounds"][dev["round"].to_numpy()[i] - 1].T
        limits[i] = end - start - 64 * dev.seconds.to_numpy()[i]
    assert (limits >= 0).all()
    return limits


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(dev[keys], d.iloc[:n][keys])
    post = h[:n, -1, 0, 13] > 0
    ongoing = np.load(DEST / "observed_local.npy", mmap_mode="r")[:n, -1, 5:, 3].any(1)
    mask = post & ~ongoing
    stop = round_limits(dev)[mask]
    death = np.load(OUT / "outcomes-local.npz")["when"][:n, 5:][mask]
    live = h[:n, -1, 5:, 5][mask] > 0
    flags = np.load(OUT / "defuseticks-local.npy", mmap_mode="r")[:n][mask].transpose(0, 2, 1)
    original = np.load(OUT / "defusestart-local.npy")[:n][mask]
    ticks = np.arange(1, 321)
    assert not flags[~live].any()
    assert not (flags & (ticks > stop[:, None, None])).any()
    assert not (flags & ((death[..., None] > 0) & (ticks >= death[..., None]))).any()
    change = np.diff(flags.astype(np.int8), axis=2, prepend=0, append=0)
    r, c, start = np.where(change == 1)
    rr, cc, end = np.where(change == -1)
    np.testing.assert_array_equal([r, c], [rr, cc])
    length = end - start
    assert (length > 0).all() and length.sum() == flags.sum()
    round_end = end == stop[r]
    horizon = (end == 320) & ~round_end
    died = (death[r, c] == end + 1) & ~round_end & ~horizon
    regular = ~(round_end | horizon | died)
    first = np.where(flags.any(2), flags.argmax(2) + 1, 0)
    records = []
    for step, offset in [(1, 1), *((8, k) for k in range(1, 9))]:
        sampled = flags[:, :, offset - 1 :: step]
        detected = np.where(sampled.any(2), offset + step * sampled.argmax(2), 0)
        if offset == 8:
            np.testing.assert_array_equal(detected, original)
        seen = start + 1 + (offset - start - 1) % step <= end
        slots = np.zeros_like(first, dtype=bool)
        slots[r[seen], c[seen]] = True
        np.testing.assert_array_equal(slots, detected > 0)
        delta = detected[slots] - first[slots]
        assert (delta >= 0).all()
        records.append(
            dict(
                step_ticks=step,
                offset_ticks=offset,
                eligible_windows=len(flags),
                partial_windows=(stop < 320).sum(),
                eligible_slots=live.sum(),
                positive_windows=slots.any(1).sum(),
                positive_slots=slots.sum(),
                episodes_detected=seen.sum(),
                episodes_missed=(~seen).sum(),
                min_observed_ticks=length[seen].min(),
                median_observed_ticks=np.median(length[seen]),
                under_8_ticks=(seen & (length < 8)).sum(),
                under_32_ticks=(seen & (length < 32)).sum(),
                round_boundary=(seen & round_end).sum(),
                horizon_boundary=(seen & horizon).sum(),
                death_next_tick=(seen & died).sum(),
                other_stop=(seen & regular).sum(),
                mean_first_delay_ticks=delta.mean(),
                max_first_delay_ticks=delta.max(),
            )
        )
    report = pd.DataFrame(records)
    print(report.to_string(index=False))
    report.to_csv(Path(__file__).with_name("development") / "defuseaudit.csv", index=False)


if __name__ == "__main__":
    main()
