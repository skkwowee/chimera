"""Separate coverage counts, individual persistence and simultaneous coverage."""

import numpy as np
import pandas as pd
from forkmix16 import inputs
from forkreserve16 import evaluate
from history16 import OUT, load_forecasts
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    n = len(load_forecasts()[0])
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    order = z[np.arange(len(ix)), :, c].argsort(1)
    cache = np.load(OUT / "forkscan-local.npz")
    s = cache["seen"][ix[:, None], order]
    joint = cache["cross"][ix[:, None], order]
    first, old, now, fixed = s.transpose(2, 0, 1, 3)
    assert now[ix < n].sum() == 5209
    assert not (joint[..., 1] & ~joint[..., 0]).any()
    assert not (joint[..., 0] & (s[:, :, :3].sum(-1) < 2)).any()
    base = x["both"]
    current = np.c_[base, now.sum(2)]
    history = np.c_[current, old.sum(2), first.sum(2)]
    peer = peer_index(h[ix, -1, :, 5] > 0)[:, 5:] - 5

    def rotate(v):
        result = np.take_along_axis(v, peer[:, None], axis=2)
        np.testing.assert_array_equal(result.sum(2), v.sum(2))
        return result

    def continuity(a, b):
        return np.c_[history, (now & b).sum(2), (now & a & b).sum(2)]

    def turns(v):
        return np.c_[current, (now & ~v).sum(2), (~now & v).sum(2)]

    rows = []
    for name, m in dict(
        current=now,
        held=first & old & now,
        new=now & ~old,
        lost=old & ~now,
        turn_in=now & ~fixed,
        turn_out=fixed & ~now,
        double=joint[:, :, 2, 0],
        wide=joint[:, :, 2, 1],
    ).items():
        v = m[ix < n]
        rows.append(dict(test=name, near=v[:, 0].sum(), far=v[:, 1].sum(), windows=v.reshape(len(v), -1).any(1).sum()))
    pd.DataFrame(rows).to_csv(OUT / "forkshiftaudit.csv", index=False)
    return ix, dict(
        routes=base,
        current=current,
        frozen=np.c_[base, fixed.sum(2)],
        history=history,
        identity=continuity(first, old),
        peer=continuity(rotate(first), rotate(old)),
        turn=turns(fixed),
        peer_turn=turns(rotate(fixed)),
        double=np.c_[current, joint[:, :, 2, 0]],
        wide=np.c_[current, joint[:, :, 2, 1]],
    )


if __name__ == "__main__":
    pairs = [
        ("frozen", "current"),
        ("current", "history"),
        ("history", "identity"),
        ("peer", "identity"),
        ("current", "turn"),
        ("peer_turn", "turn"),
        ("current", "double"),
        ("current", "wide"),
        ("double", "wide"),
    ]
    evaluate(design, pairs, "forkshift.csv")
