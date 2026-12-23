"""Pair and support controls. The swap changes the facing input for
one attacker. Wrong substitutes support on another attacker."""

import numpy as np
import pandas as pd
from crocoitepinchcontrol16 import FILE as ALT
from crocoitepinchscore16 import FILE, OUT, development, errors, plan, project, sample, score, truth


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f, np.load(ALT) as c:
        np.testing.assert_array_equal(f["s"], c["s"])
        y = truth(f)
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {
                k[len(key) :]: project(b[k].astype(float), f["feed"])
                for b in (f, c)
                for k in b.files
                if k.startswith(key)
            }
            loss = {k: errors(y, v) for k, v in pred.items()}
            score(rows, d, groups, split, "control", loss, list(y), "support")
            score(rows, d, {"all": groups["all"]}, split, "stream", loss, list(y), "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchfields.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
