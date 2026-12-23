"""Separate C4 possession from the last observed dropper position."""

import numpy as np
from crocoiteeuclasegaledrop16 import FILE as DROP
from crocoiteeuclasegalefield16 import ITEMS
from crocoiteeuclasegalerace16 import OUT, SPLITS, load, race, target, torch, train

FILE = OUT / "crocoiteeuclasegaleground-local.npz"


def ground(b, z):
    s = b["s"]
    with np.load(ITEMS) as bank:
        empty = ~bank["inv"][:, 1, :, 0].astype(bool).any(1)
    with np.load(DROP) as f:
        age = f["age"]
        last = f["pickup"]
        pos = f["pos"]
    active = empty & (age >= 0) & ((last < 0) | (age < last))
    print("empty, active, fresh", empty.sum(), active.sum(), (active & (age == 0)).sum())
    x = z["x"][s, 4, :, :3]
    old = z["x"][s, 1, :, :3]
    live = b["alive"]
    flags = np.c_[active, active * np.exp(-age / 320), active * b["state"][:, 0]]

    def around(point):
        def access(x):
            return live * active[:, None] * np.exp(-np.linalg.norm(x - point[:, None], axis=2) / 850)

        now = access(x)
        past = access(old)

        def sides(v):
            return np.c_[v[:, :5].max(1), v[:, 5:].max(1), v[:, :5].sum(1), v[:, 5:].sum(1)]

        return sides(now), sides(now) - sides(past)

    support, motion = around(pos)
    fake, _ = around(x[np.arange(len(s)), b["killer"]])
    return active, dict(
        time=flags,
        local=np.c_[flags, support],
        move=np.c_[flags, support, 6 * motion],
        fake=np.c_[flags, fake],
        access=support[:, :2],
    )


def main():
    b, z, d, plan = load()
    active, extra = ground(b, z)
    f = race(b, z)
    design = {k: f[k] for k in ("bare", "team", "joint")}
    design.update({k: np.c_[f["joint"], v] for k, v in extra.items()})
    out = {}
    for split in SPLITS:
        out.update({split + "_" + k: v for k, v in train(b, target(b, z), design, split).items()})
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
