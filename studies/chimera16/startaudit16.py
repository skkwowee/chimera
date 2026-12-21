"""Compare improvement on movement and on wins at identical preplant clocks.

Use frozen predictions. Subdivide strict event/team/map refits by pool.
The direct comparator for movement uses no endpoint census. The win
comparators are a state-only fit and the earlier movement integration.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, labels
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    _, t = data()
    r = t["r"]
    target = np.eye(4)[labels(t) @ np.array([1, 2])]
    rows = []
    for split in ["strict", "teams", "maps", "extra"]:
        with np.load(OUT / f"startvalue-{split}-local.npz") as z:
            subset = z["r"]
            at = np.searchsorted(r, subset)
            np.testing.assert_array_equal(r[at], subset)
            y = d.win.to_numpy()[subset]
            old = ((z["old"] - target[at]) ** 2).sum(1)
            new = ((z["new"] - target[at]) ** 2).sum(1)
            loss = {k: (z[k] - y) ** 2 for k in ("base", "wave", "prior")}
            delta = abs(z["wave"] - z["base"])
        for pool, m in [("core", subset < n), ("extra", subset >= n)]:
            if not m.any():
                continue
            f = d.iloc[subset[m]]
            w = weights(f)
            for task, p, q in [
                ("movement", old, new),
                ("wins", loss["base"], loss["wave"]),
                ("vs_prior", loss["prior"], loss["wave"]),
            ]:
                v = (p - q)[m]
                rows.append(
                    dict(
                        split=split,
                        pool=pool,
                        task=task,
                        n=m.sum(),
                        base=w @ p[m],
                        brier=w @ q[m],
                        gain=w @ v,
                        mean_abs_win_change=w @ delta[m],
                        **compare(f, v, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "startaudit.csv", index=False)
    print(df.iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
