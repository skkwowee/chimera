"""Does step emission add to translation and closing speed? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddamageburst16 import OUT, compare, run, study


def stride(
    rows, split, meta, g, use, u, s, v, z, swap, poses, current, cue, base, both, assess, race, extra, losses, wins
):
    prior, one = poses
    gap = current[u, v, :2] - current[u, s, :2]
    axis = gap / np.linalg.norm(gap, axis=1).clip(1)[:, None]
    vel = (current[u, s, :3] - prior[u, s, :3]) / 60
    speed = np.linalg.norm(vel[:, :2], axis=1)
    recent = np.linalg.norm(current[u, s, :2] - one[u, s, :2], axis=1) * 16 / 60
    along = (vel[:, :2] * axis).sum(1)
    cross = np.abs(vel[:, 0] * axis[:, 1] - vel[:, 1] * axis[:, 0])
    motion = np.c_[speed, recent, along, cross, np.abs(vel[:, 2]), speed * z[:, 6], along * z[:, 13]]
    step = cue[:, 3]
    # Rotate only within the same read, target and horizontal displacement band.
    band = np.digitize(speed, [0.1, 0.5, 0.8])
    group = (10 * u + v) * 4 + band
    order = np.lexsort((s, group))
    _, start, count = np.unique(group[order], return_index=True, return_counts=True)
    matched = np.empty(len(u), int)
    next_idx = np.arange(len(order)) + 1
    next_idx[start + count - 1] = start
    matched[order] = order[next_idx]
    np.testing.assert_array_equal(np.sort(matched), np.arange(len(u)))
    np.testing.assert_array_equal(group, group[matched])

    def signal(f):
        return np.c_[f, f * z[:, 6]]

    for name, mat in [
        ("move", motion),
        ("moveStep", np.c_[motion, signal(step)]),
        ("swapStep", np.c_[motion, signal(step[swap])]),
        ("bandStep", np.c_[motion, signal(step[matched])]),
        ("speed", motion[:, [0, 1, 4, 5]]),
        ("speedStep", np.c_[motion[:, [0, 1, 4, 5]], signal(step)]),
    ]:
        assess(name, race(np.c_[z, both(np.c_[base, mat])]))
    tests = [("moveStep", k) for k in ["move", "steps", "swapStep", "bandStep", "speedStep"]] + [
        ("speedStep", "speed"),
        ("move", "coverage"),
    ]
    compare(rows, meta, g, use, 0, "stride", split, extra, tests, ["pair", "fresh", "quiet"])
    compare(rows, meta, g, use, 0, "stride_edge", split, losses, tests, ["edge", "fatal", "winner"])
    compare(
        rows,
        meta,
        g,
        use,
        0,
        "stride_control",
        split,
        dict(wins, moveStep=losses["moveStep"][:, 2:]),
        [("moveStep", "direct")],
        ["winner"],
    )
    print(
        split,
        "eligible edges, changed step flags (unrestricted and matched)",
        use[u].sum(),
        (use[u] & (step != step[swap])).sum(),
        (use[u] & (step != step[matched])).sum(),
        flush=True,
    )


if __name__ == "__main__":
    audit = []
    run(prefix="worlddamagestride16", at_kill=True, offset=0, burst=partial(study, audit=audit, extension=stride))
    pd.DataFrame(audit).to_csv(OUT / "worlddamagestride16_calls.csv", index=False, float_format="%.10f")
