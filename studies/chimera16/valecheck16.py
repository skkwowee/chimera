"""Sensitivity of the site access adjustment to discontinuities.

Check whether the improvement survives disabling the update when a
living player's one-second change in route to either site exceeds
335 game units, or when it exceeds displacement by over 100 units.
Also clip only the winner correction, in probability space. These
post-hoc checks retain every development clock and preserve the
original baseline in excluded cases. Distance jumps are a heuristic.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from larchearly16 import WIN
from shoalscore16 import checks


def main():
    d, h = development()[:2]
    with np.load(OUT / "pressgrid-local.npz") as f:
        route = f["dist"][:, :, -2:, :, 0]
        live = f["live"]
    delta = abs(route[:, :, 1] - route[:, :, 0]).max(1)
    motion = np.linalg.norm(h[:, -1, :, :3] - h[:, -3, :, :3], axis=2)
    jump = ((delta > 335) & live).any(1)
    detour = ((delta > motion + 100) & live).any(1)
    rows = []
    for s in SPLITS:
        with np.load(FILE) as f:
            r = f["r"][f[s + "_test"].any(0)]
        frame = d.iloc[r].reset_index(drop=True)
        y = frame.win.to_numpy()
        for policy in ("clock", "review"):

            def pred(name, key, r=r, s=s, policy=policy):
                with np.load(OUT / f"{name}-{s}-{policy}-local.npz") as f:
                    np.testing.assert_array_equal(r, f["r"])
                    return f[key] @ WIN

            a = pred("umberjoint", "blend")
            b = pred("valeflow", "pace_safe")
            candidates = dict(
                base=a,
                pace=b,
                bounded=a + (b - a).clip(-0.01, 0.01),
                smooth=np.where(jump[r], a, b),
                physical=np.where(detour[r], a, b),
            )
            checks(
                rows,
                s,
                frame,
                "sensitivity",
                {k: dict(win=(y - p) ** 2) for k, p in candidates.items()},
                [(k, j) for k in ("base", "pace") for j in candidates if j not in ("base", k)],
                r >= 0,
                policy,
            )
    pd.DataFrame(rows).to_csv(OUT / "valecheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
