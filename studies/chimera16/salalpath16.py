"""Recompute the helper projection at both impact and update, for Salal.

Same ray and movement code as the independent cue study. Use only live
helpers and the original living shooter at each pause. No future masks.
All slots follow Salal order. Roll 16, 32, 48 ticks from that pause.
"""

import numpy as np
from history16 import OUT, development
from salalbank16 import FILE
from salalcue16 import geometry

PATHS = OUT / "salalpath-local.npz"


def main():
    with np.load(FILE) as f:
        t = dict(f)
    d = development()[0]
    n = len(t["r"])
    fields = {"e": t["e"]}
    for g, seq in [(3, [0, 0, 1, 3]), (5, [0, 1, 3, 5])]:
        frame = d.iloc[t["r"]].reset_index(drop=True)
        frame["seconds"] = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64 + (g - 3) / 8
        alive = t["alive"][:, :, g - 3]
        ally = np.zeros_like(alive)
        ally[:, :5] = t["ally"] & alive[:, :5] & alive[np.arange(n), t["threat"], None]
        z = dict(x=t["pos"][:, :, seq].transpose(0, 2, 1, 3), i=t["threat"], live=alive, ally=ally, frame=frame)
        geometry(z)
        for key, v in z["bank"].items():
            assert not v[~ally].any()
            fields[f"{key}{g}"] = v.reshape(n, 10, -1)
        print(g, ally.sum(), fields[f"motion{g}"].mean())
    if PATHS.exists():
        with np.load(PATHS) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(PATHS, **fields)


if __name__ == "__main__":
    main()
