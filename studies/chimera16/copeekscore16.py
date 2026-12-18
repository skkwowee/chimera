"""Resolve the first interaction by whether the attacker is the recent nearby shooter."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from mutual16 import EDGES, I, targets
from mutualmotionscore16 import main as evaluate
from shotdodge16 import observations


def main():
    evaluate("copeek", ("uniform", "common", "independent"))
    n = len(load_forecasts()[0])
    h = development()[1][:n]
    x = h[:, -2]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    rival = live[:, None, :] & (side[:, None] != side)
    dist = np.linalg.norm(x[:, None, :, :3] - x[:, :, None, :3], axis=3)
    near = np.where(rival, dist, np.inf)
    r, i = np.where((h[:n, -1, :, 5] > 0) & (near.min(2) <= 1000))
    j = near[r, i].argmin(1)
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:n, -2] > 0
    fired = shot[r, j]
    f = observations()
    f = f[f.scored & f.fire]
    moving = np.isin(r * 10 + i, 10 * f.row.to_numpy() + f.listener.to_numpy())
    other = I[EDGES[i, 5:]] != j[:, None]
    assert (other.sum(1) == 4).all()

    def second(p):
        return (p[r, i, 5:10] * other).sum(1)

    y = second(targets())
    rows = []
    for split in ("teams", "maps"):
        for k, p in dict(np.load(OUT / f"copeek-{split}-local.npz")).items():
            z = second(p)
            for name, m in dict(
                fire=fired, quiet=~shot[r].any(1), moving=moving & fired, isolated=fired & (shot[r].sum(1) == 1)
            ).items():
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        group=name,
                        n=m.sum(),
                        actual=y[m].mean(),
                        forecast=z[m].mean(),
                        brier=np.mean((z[m] - y[m]) ** 2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "copeekother.csv", index=False)


if __name__ == "__main__":
    main()
