"""Sensitivity checks for horizon truncation and navigation fallback.
These are retrospective scoring slices only."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitemarbleface16 import FILE, GRID, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b:
        s = a["s"]
        np.testing.assert_array_equal(s, b["s"])
        q, w = a["q"], a["w"]
        frame = z["r"][s]
        phase = (z["remaining"][s] >= 320) & (z["plant"][s] > z["t"][s] + 320)
        both = b["ok"][q, 3, w].all(1) & b["ok"][q, 6, w].all(1)
        alive = b["survive"][q, 2, w]
        filters = dict(
            phase=phase[q],
            survive=phase[q] & alive,
            nav=phase[q] & alive & both,
            defense=phase[q] & alive & both & (w >= 5),
        )
        groups = units(dict(r=frame), q, filters)
        for split in ("strict", "teams", "maps"):
            p = {k: a[split + "_" + k] for k in ("base", "face", "line", "walk")}
            score(
                rows,
                d,
                groups,
                split,
                "valid",
                {k: (v[:, 2:4].astype(float) - a["y"][:, 2:4]) ** 2 for k, v in p.items()},
                ["five", "cross"],
                "face",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitemarblerobust.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
