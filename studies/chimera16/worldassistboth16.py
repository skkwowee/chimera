"""At injury, project both ends of the helper sightline. Development spectators only."""

import numpy as np
from worldassistmove16 import evaluate, main, project, rays, strides


def study(d, u, i, allowed, designs, y, wait, prior, discharge, past, now, b, age, *, value=None):
    valid, step, own, left, peer = strides(u, i, allowed, past, now)
    other = step[u, b[u]]
    zero = np.zeros_like(own)
    src = np.stack([left, -left, own, zero, own, -own, own, step[u, peer], own], 1)
    dst = np.stack([zero, zero, zero, other, other, other, -other, other, other * 0.5], 1)
    grid = project(d, u, i, b, now, src, target=dst)
    wall, smoke = rays(d, now, age / 64)
    present = wall[u, i, b[u]]
    corner = np.c_[
        designs["aim"],
        present,
        smoke[u, i, b[u]],
        valid[u, i],
        np.linalg.norm(own, axis=1) / 31.25,
        grid[:, :2].reshape(len(u), -1),
    ]
    base = np.c_[corner, valid[u, b[u]], np.linalg.norm(other, axis=1) / 31.25]
    designs["previous"] = np.c_[corner, grid[:, 2]]
    designs["aim"] = base
    for j, key in enumerate(["helper", "target", "both", "reverse_helper", "reverse_target", "peer", "slow_target"], 2):
        designs[key] = np.c_[base, grid[:, j]]
    designs["separate"] = np.c_[base, grid[:, 2:4].reshape(len(u), -1)]
    designs["combined"] = np.c_[designs["separate"], grid[:, 4]]
    print(
        "missing target edges, clear at +32 from blocked",
        (~valid[u, b[u]]).sum(),
        grid[~present, :, 1].sum(0),
        flush=True,
    )
    if value is not None:
        return value(d, u, i, designs["combined"], y, wait, now, b, age)
    evaluate(
        d,
        u,
        i,
        allowed,
        designs,
        y,
        wait,
        prior,
        discharge,
        variants=[
            "previous",
            "helper",
            "target",
            "both",
            "reverse_helper",
            "reverse_target",
            "peer",
            "slow_target",
            "separate",
            "combined",
        ],
        prefix="worldassistboth16",
    )


if __name__ == "__main__":
    main(extension=study, motion=True)
