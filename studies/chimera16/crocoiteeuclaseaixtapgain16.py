"""Is a teammate's change of aim predictive beyond current coverage?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtaporient16 import angle
from crocoiteeuclaseaixtapturn16 import OUT, compare, context, folds, grid, main, outcomes


def run(b, d, source, r, tick, u, v, frame, recent, clear, wall, view, bank, aim, target, history):
    j = np.arange(len(r))
    base, _, _, now, ally, visible = context(r, u, v, frame, recent, clear, view, aim, history)
    y = outcomes(r, tick, u, v, bank, target)
    old = history[:, 2]
    vec = old[j, v, None, 2:5] - old[:, :, 2:5]
    vec[:, :, 2] += -19 - 14 * old[j, v, None, 7] + 18 * old[:, :, 7]
    bearing = vec / np.linalg.norm(vec, axis=2).clip(1)[:, :, None]
    yaw = np.deg2rad(old[:, :, 5])
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 2)
    mirror = bearing - 2 * (bearing * side).sum(2, keepdims=True) * side
    current = np.exp(-view[j[:, None], np.arange(10), v[:, None]] / 15)

    def change(direction):
        start = angle(old, direction)
        gain = start - angle(frame, direction)
        moved = (gain >= 20) & (start >= 35) & ally
        return np.c_[
            moved.any(1), (moved & visible).any(1), (moved * current).max(1), (np.clip(gain / 90, 0, 1) * ally).max(1)
        ]

    real = change(bearing)
    fake = change(mirror)
    state = np.c_[base, now]
    designs = dict(state=state, real=np.c_[state, real], fake=np.c_[state, fake], both=np.c_[state, real, fake])
    groups = dict(all=j >= 0, quiet=~(recent & ally).any(1), eligible=(((angle(old, bearing) >= 35) & ally).any(1)))
    print(real[:, 0].sum(), fake[:, 0].sum(), flush=True)
    rows = []
    for k, tr, te in folds(b, source):
        assert not tr[te, j].any()
        losses = {}
        for name, x in designs.items():
            pen = np.full((len(tr), x.shape[1] + 1), 10.0)
            pen[:, :8] = 2
            p = np.stack([grid(x, label * 0.998 + 0.001, tr / np.bincount(r)[r], pen)[te, j] for label in y.T], 1)
            losses[name] = (p - y) ** 2
        for scope, m in groups.items():
            compare(
                rows,
                d,
                r,
                m,
                32,
                scope,
                k[:-1],
                losses,
                [("real", "state"), ("real", "fake"), ("both", "fake")],
                ["help", "kill", "trade", "death", "win"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtapgain.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(run)
