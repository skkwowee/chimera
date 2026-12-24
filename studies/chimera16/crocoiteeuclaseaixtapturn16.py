"""Freeze positions at the forecast tick and swap allies' view angles across time."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapreplywin16 import OUT, compare, degrees, folds, grid, main
from crocoiteeuclaseaixtaptrade16 import outcomes


def context(r, u, v, frame, recent, clear, view, aim, history):
    j = np.arange(len(r))
    slots = np.arange(10)
    ally = (frame[:, :, 0] > 0) & (slots // 5 == u[:, None] // 5) & (slots != u[:, None])
    visible = clear[j[:, None], slots, v[:, None]] & ally
    near = np.exp(-np.linalg.norm(frame[:, :, 2:5] - frame[j, v, None, 2:5], axis=2) / 800) * ally
    back = np.exp(-view[j[:, None], v[:, None], slots] / 15) * ally
    base = np.c_[
        aim,
        near.max(1),
        visible.sum(1),
        (near * visible).max(1),
        (recent & ally).any(1),
        back.max(1),
        (back * visible).max(1),
    ]

    def angles(f):
        pose = np.zeros((len(r), 10, 14), "f")
        pose[:, :, :3] = frame[:, :, 2:5]
        pose[:, :, 11] = frame[:, :, 7]
        pose[:, :, 3:5] = f[:, :, 5:7]
        err = degrees(pose)[j[:, None], slots, v[:, None]]
        focus = np.exp(-err / 15) * ally
        return np.c_[focus.max(1), (focus * visible).max(1), (focus * recent).max(1)]

    early = angles(history[:, 0])
    shot = angles(history[:, 2])
    now = angles(frame)
    return base, early, shot, now, ally, visible


def run(b, d, source, r, tick, u, v, frame, recent, clear, wall, view, bank, aim, target, history):
    order = np.lexsort((u, tick, r))
    first = order[np.unique(r[order], return_index=True)[1]]
    last = order[::-1][np.unique(r[order[::-1]], return_index=True)[1]]
    y = outcomes(r, tick, u, v, bank, target)
    j = np.arange(len(r))
    base, early, shot, now, ally, _ = context(r, u, v, frame, recent, clear, view, aim, history)
    designs = dict(
        base=base,
        shot=np.c_[base, shot],
        now=np.c_[base, now],
        prior=np.c_[base, early, shot],
        both=np.c_[base, shot, now],
        full=np.c_[base, early, shot, now],
    )
    groups = dict(all=j >= 0, quiet=~(recent & ally).any(1), off=(shot[:, 0] < np.exp(-1)) & ally.any(1))
    print([(k, m[first].sum(), y[first][m[first]].sum(0)) for k, m in groups.items()], flush=True)
    rows = []
    for selection, subset in [("first", first), ("last", last), ("pooled", j)]:
        print(selection, y[subset].sum(0))
        for k, tr, te in folds(b, source[subset]):
            idx = np.arange(len(subset))
            assert not tr[te, idx].any()
            losses = {}
            for name, x in designs.items():
                pen = np.full((len(tr), x.shape[1] + 1), 10.0)
                pen[:, :8] = 2
                p = np.stack(
                    [
                        grid(x[subset], label * 0.998 + 0.001, tr / np.bincount(r[subset])[r[subset]], pen)[te, idx]
                        for label in y[subset].T
                    ],
                    1,
                )
                losses[name] = (p - y[subset]) ** 2
            pairs = [
                ("now", "base"),
                ("shot", "base"),
                ("now", "shot"),
                ("both", "shot"),
                ("both", "now"),
                ("full", "prior"),
                ("both", "prior"),
            ]
            scopes = groups.copy()
            if selection == "pooled":
                earliest = np.full(r.max() + 1, tick.max() + 1)
                np.minimum.at(earliest, r, tick)
                scopes.update(single=np.isin(j, first), opening=tick == earliest[r], later=tick > earliest[r])
            for scope, m in scopes.items():
                compare(
                    rows,
                    d,
                    r[subset],
                    m[subset],
                    32,
                    selection + "_" + scope,
                    k[:-1],
                    losses,
                    pairs,
                    ["help", "kill", "trade", "death", "win"],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(run)
