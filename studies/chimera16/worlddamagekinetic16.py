"""Decompose directional movement and test relative closing and height. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worlddamageburst16 import OUT, compare, run, study


def kinetic(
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

    def projected(m):
        dot = (m[:, :2] * axis).sum(1)
        lat = m[:, 0] * axis[:, 1] - m[:, 1] * axis[:, 0]
        return dot, lat

    peer = vel[swap]
    alt, side = projected(peer)
    wrong = np.c_[
        speed[swap], recent[swap], alt, np.abs(side), np.abs(peer[:, 2]), speed[swap] * z[:, 6], alt * z[:, 13]
    ]
    # Keep the real speed and reassign direction only when a teammate is moving.
    alt_dir = np.where(
        (speed[swap] > 0.01)[:, None], peer[:, :2] / np.maximum(speed[swap], 0.01)[:, None] * speed[:, None], vel[:, :2]
    )
    dot, lat = projected(alt_dir)
    wrong_dir = np.c_[speed, recent, dot, np.abs(lat), np.abs(vel[:, 2]), speed * z[:, 6], dot * z[:, 13]]
    relative = vel - (current[u, v, :3] - prior[u, v, :3]) / 60
    closing, lateral = projected(relative)
    height = (current[u, v, 2] - current[u, s, 2]) / 100
    delta = relative[:, 2]
    vertical = np.c_[height, np.abs(height), height * z[:, 6], delta, delta * np.sign(height)]
    rel = np.c_[np.maximum(closing, 0), np.abs(lateral), closing * z[:, 6], np.abs(lateral) * z[:, 13]]
    cols = np.arange(7)
    for name, mat in [
        ("move", motion),
        ("speed", motion[:, [0, 1, 4, 5]]),
        ("noApproach", motion[:, [0, 1, 3, 4, 5]]),
        ("noLateral", motion[:, cols != 3]),
        ("noVertical", motion[:, cols != 4]),
        ("noRecent", motion[:, cols != 1]),
        ("wrongMove", wrong),
        ("wrongDir", wrong_dir),
        ("relative", np.c_[motion, rel]),
        ("height", np.c_[motion, vertical]),
        ("combined", np.c_[motion, vertical, rel]),
    ]:
        assess(name, race(np.c_[z, both(np.c_[base, mat])]))
    tests = [
        ("move", k)
        for k in ["speed", "noApproach", "noLateral", "noVertical", "noRecent", "wrongMove", "wrongDir", "coverage"]
    ] + [(k, "move") for k in ["relative", "height", "combined"]]
    compare(rows, meta, g, use, 0, "kinetic", split, extra, tests, ["pair", "fresh", "quiet"])
    compare(rows, meta, g, use, 0, "kinetic_edge", split, losses, tests, ["edge", "fatal", "winner"])
    compare(
        rows,
        meta,
        g,
        use,
        0,
        "kinetic_control",
        split,
        dict(wins, move=losses["move"][:, 2:]),
        [("move", "direct")],
        ["winner"],
    )
    print(
        split,
        "direction alternatives",
        np.sum(use[u] & (speed[swap] > 0.01) & (speed > 0.01) & (swap != np.arange(len(s)))),
        flush=True,
    )


if __name__ == "__main__":
    audit = []
    run(prefix="worlddamagekinetic16", at_kill=True, offset=0, burst=partial(study, audit=audit, extension=kinetic))
    pd.DataFrame(audit).to_csv(OUT / "worlddamagekinetic16_calls.csv", index=False, float_format="%.10f")
