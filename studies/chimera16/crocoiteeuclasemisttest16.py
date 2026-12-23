"""Compare outcome prices and scale checks by round and series."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistscore16 import canonical, losses, score, units
from crocoiteeuclasemistvalue16 import FILE, OUT, SPLITS, load


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    clean = canonical(r, t)
    plan = units(
        dict(r=ids), r, dict(all=r >= 0, canonical=clean, even=size[:, 0] == size[:, 1], short=size.min(1) == 1)
    )
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            k = split + "_"
            x = {name[len(k) :]: losses(b["win"], f[name]) for name in f if name.startswith(k)}
            score(rows, d, plan, split, "price", x, ["win", "log"], "anchor")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemisttest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
