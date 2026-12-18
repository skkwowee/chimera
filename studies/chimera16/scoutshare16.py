"""Compare first-observer concentration with independent within-target reassignments."""

import numpy as np
from history16 import OUT, development
from retaliatescore16 import evaluate
from routeeconomy16 import features


def blocks(view, h, side):
    ids = np.arange(5) + side * 5
    enemy = np.arange(5) + (1 - side) * 5
    live = h[:, -9:, ids, 5] > 0
    seen = view[:, :, ids][:, :, :, enemy]
    count = seen.sum(2)
    known = count.any(1)
    first = count.astype(bool).argmax(1)
    last = 8 - count[:, ::-1].astype(bool).argmax(1)
    row = np.arange(len(h))[:, None]
    hit = seen[row, first, :, np.arange(5)]
    pool = live[row, first]
    assert not (hit & ~pool).any()
    alive = live[:, -1, None, :]
    stale = known & (last < 8) & (h[:, -1, enemy, 5] > 0)
    width = hit.sum(2)
    control = np.column_stack(
        [
            known.sum(1),
            stale.sum(1),
            count.sum((1, 2)) / 9,
            (count > 0).sum((1, 2)) / 9,
            width.sum(1),
            ((8 - last) * known).sum(1) / 8,
            (count[:, -1] > 0).sum(1),
            live[:, 0].sum(1) - live[:, -1].sum(1),
        ]
    )

    def summary(w):
        assert np.array_equal(w.sum(2), width)
        share = (w / width.clip(min=1)[:, :, None]).sum(1)
        return np.column_stack(
            [
                share.max(1),
                np.square(share).sum(1) / known.sum(1).clip(min=1),
                (share > 0).sum(1),
                (stale & ~(w & alive).any(2)).sum(1),
            ]
        )

    rng = np.random.default_rng(16080 + side)
    null = []
    for _ in range(8):
        rank = np.where(pool, rng.random(pool.shape), 2.0).argsort(2).argsort(2)
        null.append(summary(rank < width[:, :, None]))
    return control, summary(hit), np.mean(null, axis=0), null[0]


def main():
    d, h, _, _ = development()
    view = np.load(OUT / "pastview-local.npz")["possible"]
    left, right = [blocks(view, h, side) for side in (0, 1)]
    context, actual, expected, random = [x - y for x, y in zip(left, right, strict=True)]
    state, pre = features(d, h)
    base = np.c_[state["clock_linear"], context]
    common = np.c_[base, expected]
    models = dict(
        base=base,
        common=common,
        actual=np.c_[common, actual],
        random=np.c_[common, random],
        load=np.c_[common, actual[:, 0]],
        loss=np.c_[common, actual[:, 3]],
        breadth=np.c_[common, actual[:, 2]],
    )
    use = (left[0][:, 0] >= 2) | (right[0][:, 0] >= 2)
    evaluate(d, models, pre, use, "scoutshare.csv")


if __name__ == "__main__":
    main()
