"""Score sampled location features on held-out development series."""

import numpy as np
import pandas as pd
from crocoitebearingdirection16 import FILE, development, g, sample
from crocoitebondscore16 import OUT, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        y = f["y"]
        u = f["u"]
        own = f["own"]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        plan = units(dict(r=ids), r, dict(all=u >= 0, own=own, ally=~own))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {key[len(split) + 1 :]: f[key].astype(float) for key in f.files if key.startswith(split + "_")}
            score(
                rows,
                d,
                plan,
                split,
                "fields",
                {k: (v - y) ** 2 for k, v in pred.items()},
                ["contact", "quick", "give", "take", "kill", "death"],
                "aim",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitebearingangles.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
