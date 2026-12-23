"""Identify which teammate events inform support before the landmark."""

import numpy as np
from crocoiteeuclasekiteguard16 import degrees
from crocoiteeuclaselarchnet16 import DATA, OUT, SPLITS, fit, labels, load, torch
from crocoitefeednet16 import events

FILE = OUT / "crocoiteeuclaselarchtrace-local.npz"


def features(b, z, a):
    q, p, v = a["q"], a["p"], a["rival"]
    s = b["s"]
    x = z["x"][s, 4]
    r = q[:, None]
    j = v[:, None]
    ally = p[:, None] // 5 * 5 + np.arange(5)
    peers = a["peers"]
    angles = degrees(x)
    valid = peers & (x[r, ally, 14] <= 0) & z["view"][s, 3][r, ally, j]
    exact = np.exp(-angles[r, ally, j] / 35) * valid
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    dist = np.linalg.norm(x[r, ally, :3] - x[r, j, :3], axis=2)
    base = np.c_[a["base"], a["full"], valid.sum(1), valid.any(1), a["move"], a["recent"]]
    ranks = peers.cumsum(1) - 1
    size = peers.sum(1, keepdims=True).clip(1)
    perm = np.take_along_axis(np.argsort(~peers, axis=1, kind="stable"), (ranks + 1) % size, axis=1)

    def cues(low, high, swap=False):
        out = []
        for k, scale in (("step", 650), ("shot", 1600), ("give", 1600)):
            seen = (count(k, low, high) > 0)[r, ally]
            if swap:
                seen = np.take_along_axis(seen, perm, axis=1)
            cue = seen * peers * np.exp(-dist / scale)
            out.extend([cue.max(1), (cue * exact).max(1)])
        return np.stack(out, 1)

    v = cues(-17, -1)
    return dict(
        base=base,
        fresh=np.c_[base, v],
        wrong=np.c_[base, cues(-17, -1, True)],
        old=np.c_[base, cues(-49, -33)],
        step=np.c_[base, v[:, :2]],
        shot=np.c_[base, v[:, 2:4]],
        damage=np.c_[base, v[:, 4:]],
        now=np.c_[base, cues(-16, 0)],
    )


def main():
    b, z, d, _ = load()
    with np.load(DATA) as f:
        a = dict(f)
    q = a["q"]
    design = features(b, z, a)
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        for key, y in labels(a).items():
            for name, v in design.items():
                out[split + "_" + key + "_" + name] = fit(
                    v[:, None],
                    np.ones((len(q), 1), bool),
                    y[:, None],
                    tr,
                    te,
                    penalty=8,
                    independent=True,
                    iterations=30,
                    limit=1.25,
                )[:, 0]
            print(split, key, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
