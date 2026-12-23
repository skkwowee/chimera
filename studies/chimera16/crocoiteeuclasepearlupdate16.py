"""Matched logistic refits at the follow-up kill. Change only the time or identity of evidence."""

import numpy as np
from crocoiteeuclaseflanknet16 import fit
from crocoiteeuclasepearldata16 import RAY, degrees, events, rotate
from crocoiteeuclasepearlnet16 import SPLITS, load, path, torch


def designs(b, z, a):
    old, new = a["orig"], a["newer"]
    shooter = a["slot"]
    n = np.arange(len(new))
    s = b["s"]
    live = b["alive"][new]
    rivals = live & (np.arange(10) // 5 != shooter[:, None] // 5)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    with np.load(RAY) as f:
        proj = f["instant"] @ np.array([0.45, 0.35, 0.2])

    def snapshot(q):
        x = z["x"][s[q], 4]
        prev = z["x"][s[q], 3]
        speed = np.linalg.norm(x[:, :, :2] - prev[:, :, :2], axis=2) * 64 / 300
        view = z["view"][s[q], 3][n, :, shooter] * rivals
        ready = (x[:, :, 14] <= 0) * rivals
        aligned = np.exp(-degrees(x)[n, :, shooter] / 25) * ready
        aim = aligned * view
        future = proj[q, :, shooter % 5] * aligned
        near = np.exp(-np.linalg.norm(x[:, :, :3] - x[n, shooter, None, :3], axis=2) / 700) * rivals

        def high(v):
            return v.max(1)

        geometry = np.c_[
            high(near),
            near.sum(1),
            high(aim),
            aim.sum(1),
            high(future),
            future.sum(1),
            view.sum(1),
            x[n, shooter, 5] / 100,
            x[n, shooter, 7] / 4500,
            x[n, shooter, 14] > 0,
        ]
        move = np.c_[speed[n, shooter], high(speed * near), high(speed * aim)]

        def activity(swap=False):
            terms = []
            for key in ("step", "shot", "give"):
                signal = (count(key, -17, -1) > 0)[q]
                if swap:
                    signal = signal[n[:, None], rotate(live)]
                terms.extend([signal[n, shooter], high(signal * aim), high(signal * near)])
            return np.stack(terms, 1)

        return geometry, move, activity(), activity(True), aim

    before, v, oldcue, _, prior = snapshot(old)
    after, w, cue, peer, current = snapshot(new)
    shared = np.c_[
        np.ones(len(n)), a["time"] / 128, np.log(a["time"] / 128), shooter < 5, rivals.sum(1) / 4, live.sum(1) / 10
    ]
    updated = np.c_[shared, after]
    moved = np.c_[updated, w]
    delta = np.c_[
        np.maximum(current - prior, 0).max(1), np.maximum(prior - current, 0).max(1), (current * prior).sum(1)
    ]
    return dict(
        before=np.c_[shared, before],
        after=updated,
        moved=moved,
        prior=np.c_[moved, oldcue],
        cue=np.c_[moved, cue],
        peer=np.c_[moved, peer],
        both=np.c_[moved, before, v, delta],
        full=np.c_[moved, before, v, delta, cue, oldcue],
    )


def main():
    b, z, _, _ = load()
    with np.load(path("refresh")) as f:
        a = dict(f)
    x = designs(b, z, a)
    out = {}
    q = a["newer"]
    y = a["y"][:, None]
    for split in SPLITS:
        for name, v in x.items():
            out[split + "_" + name] = fit(
                v[:, None],
                np.ones_like(y),
                y,
                b[split + "_tr"][:, q],
                b[split + "_te"][:, q],
                penalty=5,
                independent=True,
                iterations=40,
                limit=1.25,
            )[:, 0]
        print(split, torch.cuda.max_memory_allocated())
    np.savez(path("update"), **out)


if __name__ == "__main__":
    main()
