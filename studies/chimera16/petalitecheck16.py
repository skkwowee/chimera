"""Petalite. Can the reply model name the right teammate?

For each victim with an ally, five slots plus no response. Sum six-way
Brier over eligible victims. Rotate predictions over available allies
except self, preserving response odds. Spread allocates those odds
equally, nearest assigns them to one player. Also evaluate conditional
on a true response, averaging within clock for uncertainty. Development.
"""

import numpy as np
import pandas as pd
from petalitescore16 import OUT, SPLIT, read, record, setup
from petalitetriad16 import TEST, path


def roles(z, b, u):
    n = len(u)
    live = b["live"].reshape(n, 2, 5)
    ok = live[:, :, :, None] & live[:, :, None, :] & ~np.eye(5, dtype=bool)
    slots = np.arange(5)
    peer = np.broadcast_to(slots, ok.shape).copy()
    for step in range(4, 0, -1):
        other = (slots + step) % 5
        peer = np.where(ok[..., other], other, peer)
    now = z["pos"][u, 2][np.arange(n)[:, None], z["order"][u]].reshape(n, 2, 5, -1)
    d = np.linalg.norm(now[:, :, :, None, :3] - now[:, :, None, :, :3], axis=4)
    nearest = np.eye(5)[np.where(ok, d, 1e6).argmin(3)] * ok

    def apply(p, k):
        if k == "cycle":
            return np.take_along_axis(p, peer, -1) * ok
        if k == "near":
            return nearest * p.sum(3, keepdims=True)
        if k == "spread":
            return ok * p.sum(3, keepdims=True) / ok.sum(3, keepdims=True).clip(1)
        return p

    return apply


def main():
    z, b, u, frame, use = setup()
    swap = roles(z, b, u)
    obs = b["helper"].reshape(-1, 2, 5, 5).astype(float)
    obs /= obs.sum(-1, keepdims=True).clip(1)
    covered = obs.sum((1, 2, 3))
    timely = obs * (b["delay"].reshape(-1, 2, 5, 1) <= 32)
    survived = obs * b["y"][..., 5].reshape(-1, 2, 5, 1)
    valid = b["eligible"].reshape(-1, 2, 5)

    def brier(d):
        return ((d * d).sum(3) + d.sum(3) ** 2).sum((1, 2))

    def errors(q, k):
        def block(start):
            return q[..., start : start + 5].reshape(-1, 2, 5, 5)

        a = 5 if k == "direct" else 0
        p = swap(block(a), k)
        remaining = swap(block(a + 10), k)
        d = p - obs
        conditional = p / p.sum(3, keepdims=True).clip(1.0e-9)
        given = (((conditional - obs) ** 2) * obs.sum(-1, keepdims=True)).sum((1, 2, 3)) / covered.clip(1)
        out = dict(name=brier(d), live=brier(remaining - survived), help=(d.sum(3) ** 2).sum((1, 2)), given=given)
        if k == "other":
            out["quick"] = brier(block(20) - timely)
            out["late_alone"] = (((block(35).sum(3) - b["y"][..., 4].reshape(-1, 2, 5)) * valid) ** 2).sum((1, 2))
        return out

    rows = []
    for s in SPLIT:
        q = read(u, s, "link", path)
        score = errors(q, "other")
        tests = {k: errors(q, k) for k in ("direct", "cycle", "near", "spread")}
        for k in ("range", "pool") + (TEST if s == "strict" else ()):
            tests[k if k != "direct" else "solo"] = errors(read(u, s, k, path), "direct" if k == "direct" else "other")
        record(
            rows,
            s,
            frame,
            {k: v & (covered > 0) for k, v in use.items()},
            score,
            {k: dict(given=v.pop("given")) for k, v in tests.items()},
        )
        record(rows, s, frame, use, score, tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "petalitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='name' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
