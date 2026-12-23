"""Grid recovery preceding pair damage. Exact pre-hit poses never enter
the training labels. A sustained handoff requires consecutive samples."""

import numpy as np
import pandas as pd
from crocoitedenseray16 import AUDIT, GRID, OUT, ROOT
from crocoitedenseray16 import FILE as RAYS

FILE = ROOT.parent / "crocoitedenselabel-path-local.npz"
NAMES = [
    "line",
    "early",
    "ready",
    "double",
    "first",
    "clean",
    "beaten",
    "handoff",
    "convert",
    "punish",
    "trade",
    "dead",
    "ordered",
    "unseen",
    "opposed",
]


def clocks(f, a):
    s, w, p, v, q, give, take, vacant = [a[k] for k in ("s", "w", "p", "v", "q", "give", "take", "vacant")]
    for k in ("s", "p", "v", "w"):
        np.testing.assert_array_equal(a[k], f[k])
    hit = np.minimum(give, take)
    first = give < take
    line = f["line"][:, : len(GRID)]
    angle = f["angles"][:, : len(GRID)]
    flash = f["flash"][:, : len(GRID)]
    up = f["orig"][:, : len(GRID)]
    prior = hit[:, None] > GRID

    def earliest(mask):
        return np.where(mask, GRID, 999).min(1)

    def pack(keep):
        access = line & prior & keep
        ready = access & ~flash[:, :, 0] & (angle[:, :, 0] <= 10)
        opponent = f["back"][:, : len(GRID)] & prior & keep & ~flash[:, :, 1] & (angle[:, :, 1] <= 10)
        stamp = earliest(access)
        double = np.zeros_like(ready)
        sampled = np.flatnonzero(keep)
        double[:, sampled[1:]] = ready[:, sampled[1:]] & ready[:, sampled[:-1]]
        at = earliest(double & up)
        # The original player must have no earlier ray even when that
        # pair has already exchanged damage before the teammate.
        original = earliest(line & keep)
        blocked = np.full(q.max() + 1, 999)
        np.minimum.at(blocked, q[w == v], original[w == v])
        hand = (w != v) & vacant & (at < blocked[q])
        return (
            np.c_[
                stamp < 999,
                stamp <= 64,
                ready.any(1),
                double.any(1),
                first,
                first & (take == 999),
                take < give,
                hand,
                hand & first,
                hand & (take < give),
                a["y"][:, 15],
                a["y"][:, 13],
                give != take,
                first & (stamp == 999),
                opponent.any(1),
            ].astype("f"),
            stamp,
            at,
        )

    dense, stamp, at = pack(GRID > 32)
    sparse, _, _ = pack(np.isin(GRID, [48, 64]))
    return dense, sparse, stamp, at


def main():
    with np.load(AUDIT) as a, np.load(RAYS) as f:
        dense, sparse, stamp, at = clocks(f, a)
        s, w, v, give, take, vacant, time = [a[k] for k in ("s", "w", "v", "give", "take", "vacant", "time")]
        exact = f["line"][:, -1]
        ok = f["ok"][:, -1]
        wall = f["wall"][:, -1]
        back = f["back"][:, -1]
        same = (f["line"][:, : len(GRID)] & (np.minimum(give, take)[:, None] == GRID)).any(1)
        rows = []
        for scope, mask in dict(
            all=s >= 0,
            first=give < take,
            second=take < give,
            no_sample=(give < take) & (time == 999),
            early_miss=(give < take) & (time == 999) & (give <= 64),
            original=w == v,
            relief=vacant & (w != v),
            handoff=dense[:, 7] > 0,
        ).items():
            for name, keep in dict(all=s >= 0, grid=stamp < 999, missing=stamp == 999).items():
                j = mask & keep
                rows.append(
                    dict(
                        scope=scope,
                        group=name,
                        n=j.sum(),
                        sparse=sparse[j, 0].sum(),
                        valid=ok[j].sum(),
                        exact=exact[j].sum(),
                        back=back[j].sum(),
                        smoke=(wall & ~exact & j).sum(),
                        same=same[j].sum(),
                        **dict(zip(NAMES, dense[j].sum(0), strict=True)),
                    )
                )
        np.savez(FILE, s=s, w=w, v=v, dense=dense, sparse=sparse, stamp=stamp, at=at)
        pd.DataFrame(rows).to_csv(OUT / "crocoitedenselabel.csv", index=False)


if __name__ == "__main__":
    main()
