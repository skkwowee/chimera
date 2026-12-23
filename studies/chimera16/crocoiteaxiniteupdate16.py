"""As-of-frame sight nowcasts. At each frame, use the viewer's
observed pose, smoke and preceding negative observations only."""

import numpy as np
import pandas as pd
from crocoiteaxinitescore16 import CAST, FILE, GRID, OUT, development, norm, plans, sample, score, units


def update(a, b, c, split, j):
    seen = c["seen"][:, :, :25]
    pp, _ = plans(a, b, c, split, 32 if j <= 4 else 64)
    evidence = seen[:, 1:j].sum(1)
    now = seen[:, j]
    result = {}
    for mode in ("local", "bare", "full", "mirror"):
        weights = norm(pp[mode][:, :25])
        result[mode] = (weights * now).sum(1)
        for decay, name in ((0.45, "soft"), (0.05, "hard")):
            result[mode + "_" + name] = (norm(weights * decay**evidence) * now).sum(1)
    result.update(frozen=now[:, 12].astype(float), linear=c["seen"][:, j, 25].astype(float), uniform=now.mean(1))
    return result


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(GRID) as a, np.load(FILE) as b, np.load(CAST) as c:
        meta = dict(r=z["r"][a["s"]])
        q = c["q"]
        for split in ("strict", "teams", "maps"):
            out = []
            masks = []
            for j in range(2, 9):
                prior = ~c["truth"][:, 1:j].any(1)
                eligible = prior & c["active"][:, j]
                masks.append(eligible)
                out.append(update(a, b, c, split, j))
            truth = c["truth"][:, 2:].T.ravel()
            active = np.concatenate(masks)
            ids = np.tile(q, 7)
            groups = units(
                meta,
                ids,
                dict(
                    all=active,
                    clean=active & np.tile(a["double"] & a["wall"], 7),
                    late=active & (np.repeat(np.arange(2, 9), len(q)) >= 5),
                ),
            )
            pp = {k: np.concatenate([p[k] for p in out]) for k in out[0]}
            costs = {k: np.c_[(p - truth) ** 2, p - truth, (p >= 0.5) != truth] for k, p in pp.items()}
            score(rows, d, groups, split, "first", costs, ["brier", "bias", "error"], "local_soft")
            if split == "strict":
                print(active.sum(), truth[active].sum(), pp["local_soft"][active].mean())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxiniteupdate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
