"""Triplet opportunity summaries. An opponent A can kill B and be exposed
to B's teammate C. Weights use landmark and projected pose only."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, RAY, data
from crocoitefeednet16 import events, sample

FILE = OUT / "crocoiteeuclasenacresign-local.npz"
MODES = ("geom", "shot", "step", "hit", "response", "wrong", "old", "back", "blind", "swap")


def main():
    b = data()
    z = sample()
    s = b["s"]
    x = z["x"][s, 4]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    live = b["alive"]
    perm = rotate(live)
    # index possible B victims and A shooters
    i, j = np.where(np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    k = 5 * (i[:, None] // 5) + np.arange(5)
    row = np.arange(len(s))[:, None]
    r = row[..., None]
    keep = live[:, i] & live[:, j]
    eligible = keep[..., None] & live[:, k] & (k != i[:, None])
    near = np.exp(-np.linalg.norm(x[:, i, None, :3] - x[:, k, :3], axis=-1) / 600)
    with np.load(RAY) as f:
        proj = f["projection"]
    out = {}
    for mode in MODES:
        end = -40 if mode == "old" else 0
        pulse = {name: count(name, end - 16, end, clock) > 0 for name in ("shot", "step", "take", "give")}
        path = proj[:, :, :, int(mode == "back")]
        focus = path[..., 1].mean(-1)
        line = path[..., 0].mean(-1)
        B = i
        A = j
        C = perm[:, k] if mode == "wrong" else k
        mark = perm[:, k] if mode == "swap" else C
        primary = keep * (0.1 * line[row, B, A % 5] + focus[row, B, A % 5])
        if mode == "blind":
            primary = keep.astype("f")
        cover = focus[r, A[:, None], C % 5]
        access = line[r, A[:, None], C % 5]
        pair = eligible * primary[..., None] * (0.1 * access + cover)
        geometry = [
            pair.sum((1, 2)),
            pair.max((1, 2)),
            (pair * near).sum((1, 2)),
            (primary * (access * eligible).max(-1)).sum(1),
        ]
        cues = []
        for key in ("shot", "step", "take", "give"):
            if mode in ("shot", "step") and mode != key:
                continue
            if mode == "hit" and key in ("shot", "step"):
                continue
            q = pulse[key]
            cues.extend(
                [
                    (pair * q[r, mark]).sum((1, 2)),
                    (pair * q[:, A, None]).sum((1, 2)),
                    (pair * q[:, B, None]).sum((1, 2)),
                ]
            )
        out[mode] = np.column_stack(geometry if mode == "geom" else [*geometry, *cues])
        assert np.isfinite(out[mode]).all()
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
