"""Future-free movement projections at all regular preplant pauses.

Raycast each living pair, applying velocity from the previous 250 ms.
Move self only, opponent only, or both, stop at obstacles, then sample
eye and chest. Also probe reversed and reassigned motion and both
lateral directions. A clear ray need not be visible to a player.
"""

import numpy as np
import pandas as pd
from gapcorner16 import paths
from history16 import OUT, development
from prismboard16 import BACK
from reticleevent16 import data


def main():
    d, h = development()[:2]
    t = data()
    r = t["r"]
    past = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    x = h[r, -1]
    np.testing.assert_allclose(past[r, -1, :, :3], x[:, :, :3], atol=0.01)
    e, a, b, raw = paths(d.iloc[r].reset_index(drop=True), x, past[r, -3])
    rays = np.zeros((len(r), 50, 5, 3, 3), bool)
    rays[e, 5 * a + b % 5] = raw
    assert (a // 5 != b // 5).all()
    np.savez(OUT / "apexray-local.npz", r=r, rays=rays)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        wall = f["state"][:, :, 13] > 0
        live = f["valid"]
    now = wall | wall[:, BACK]
    assert live.sum() == len(e)
    first = np.minimum(t["hurt"], t["hurt"][:, BACK])
    rows = []
    for name, k in [("forward", 0), ("reverse", 1), ("other", 2), ("lateral", slice(3, 5)), ("all", slice(0, 5))]:
        v = rays[:, :, k].reshape(len(r), 50, -1).any(2)
        assert not v[~live].any()
        for scope, mask in [("open", now), ("closed", live & ~now)]:
            m = (mask & (v | v[:, BACK]))[:, :25]
            sec = first[:, :25][m] / 64
            rows.append(
                dict(
                    scope=scope,
                    model=name,
                    n=m.sum(),
                    clocks=m.any(1).sum(),
                    early=(sec < 1).sum(),
                    later=((sec >= 1) & (sec <= 3)).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apexray.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
