"""Rank returners conditional on sampled injuries with at least two alternatives."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, x, y, lag, prior = candidates(d, h)
    use = r[idx] < n
    r, j = r[r < n], j[r < n]
    idx, k, y, lag = idx[use], k[use], y[use], lag[use]
    cache = np.load(OUT / "retaliate-local.npz")
    a = cache["answer"][r, j]
    age, src = cache["event"][r, j, :2].T
    ally = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    quiet = ~(ally & (a[..., 3:5].any(2) | a[..., 6:].any(2))).any(1)
    valid = np.bincount(idx, minlength=len(r)) >= 2
    simultaneous = (ally & (a[..., 7] > 0)).any(1)
    assert np.bincount(idx[y], minlength=len(r)).max() == 1
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    gap = np.linalg.norm(pose[idx, k, :3] - pose[idx, j[idx], :3], axis=1)
    view = np.load(OUT / "pastview-local.npz")["possible"][r[idx], 7 - age[idx] // 32, k, src[idx]]
    angle = x["geom"][use, -10]
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"impacthelper-{split}-local.npz")
        np.testing.assert_array_equal(pred["k"], k)
        for key, score in dict(
            nearest=-gap,
            aim=-angle,
            sight=view * 4 - angle,
            prior=pred["prior"],
            coarse=pred["coarse"],
            full=pred["full"],
            wrong=pred["wrong"],
        ).items():
            order = np.lexsort((k, -score, idx))
            chosen = order[np.unique(idx[order], return_index=True)[1]]
            for name, mask in dict(all=valid, quiet=quiet & valid, no_ties=valid & ~simultaneous).items():
                select = chosen[mask[idx[chosen]]]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        scope=name,
                        injuries=len(select),
                        responses=y[mask[idx]].sum(),
                        correct=y[select].sum(),
                        after16=(lag[select] > 16).sum(),
                        late_total=(lag[mask[idx]] > 16).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactrank.csv", index=False)
    print(out.query("split=='maps'").to_string(index=False))


if __name__ == "__main__":
    main()
