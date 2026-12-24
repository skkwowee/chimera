"""Compare role selection with simple closest and furthest baselines."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclaseorbitgear16 import OUT, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with np.load(store("survive")) as a, np.load(store("gear")) as g, np.load(store("first")) as f:
        i, j, y = a["i"], a["j"], a["y"]

        def total(v):
            return np.bincount(i, weights=v, minlength=len(q))

        count = total(np.ones(len(i)))
        partial = keep & (total(y) > 0) & (total(y) < count)
        multi = keep & g["touch"] & (count > 1)
        for split in SPLITS:
            k = split + "_"
            for name, mask, label, sign in (("first", multi, f["first"], -1), ("survivor", partial, y, 1)):
                groups = units(dict(r=ids), r, dict(choice=mask))
                choices = {
                    "uniform": np.ones(len(i)),
                    "nav": sign * f[k + "nav"],
                    "line": sign * f[k + "line"],
                    "kit": g["kit"][i, j] * 1.0,
                }
                if name == "first":
                    choices.update(
                        {
                            key[len(k) :]: f[key]
                            for key in f
                            if key.startswith(k) and key[len(k) :] not in ("nav", "line")
                        }
                    )
                else:
                    start = k + "plant_"
                    choices.update({key[len(start) :]: a[key] for key in a if key.startswith(start)})
                val = {}
                for key, p in choices.items():
                    m = np.full((len(q), 5), -np.inf)
                    m[i, j] = p
                    top = m.max(1)[i] == p
                    val[key] = (1 - total(top * label) / total(top).clip(1))[:, None]
                for ref in ("uniform", "nav", "path"):
                    score(rows, d, groups, split, name, val, ["miss"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseorbitrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
