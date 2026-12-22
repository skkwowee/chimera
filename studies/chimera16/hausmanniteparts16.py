"""Hausmannite. Score partial state refresh at fixed post-kill clocks.

Primary is Joint against Frozen at 16 ticks. Clean excludes all
subsequent gun HP exchanges involving the killer through the look.
Quiet additionally requires no gunshot by any current rival between
the initial look and this update. Use complete prefixes only.
Exploratory development comparisons with fixed-fit series intervals.
"""

import numpy as np
import pandas as pd
from aragonitebank16 import window
from hausmannitegate16 import FILE as GATE
from hausmannitemix16 import FILE
from hausmannitescore16 import OUT, STEP, assess_one, decode, development, gather, outcomes, read


def silent(z):
    old = z["anchor"]
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"][old], 32)
    _, t, i, _, gun, k, _ = e.T
    ok = (t <= z["tick"][a]) & (i >= 0) & (gun == 1) & (k == 2) & (i // 5 != z["killer"][a] // 5) & z["live"][a, i % 5]
    return np.bincount(a[ok], minlength=len(old)) == 0


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    y = decode(np.eye(22)[outcomes(z)])
    clean = z["hp"][z["anchor"]] > z["dt"]
    quiet = clean & silent(z)
    rows = []
    for s in ("strict", "teams", "maps"):
        p = gather(FILE, z, s)
        q = gather(GATE, z, s)
        if s == "strict":
            np.testing.assert_array_equal(p["refresh"], q["direct"])
        p["refresh"] = q["direct"]
        decoded = {k: decode(v) for k, v in p.items()}
        for dt in STEP[1:]:
            now = z["dt"] == dt
            for tag, m in (("all", now), ("clean", now & clean), ("quiet", now & quiet)):
                if dt != 16 and tag == "clean":
                    continue
                for task in ("actor", "safe", "joint"):
                    v = {k: a[task] for k, a in decoded.items()}
                    assess_one(rows, z, frame, s, m, tag + str(dt), task, y[task], v, "joint")
                    if task == "actor":
                        assess_one(rows, z, frame, s, m, tag + str(dt), task, y[task], v, "refresh")
    pd.DataFrame(rows).to_csv(OUT / "hausmanniteparts.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
