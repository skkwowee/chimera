"""Opening win forecast comparisons against competition."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekyaniteprice16 import FILE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        y = a["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k] for k in a.files if k.startswith(key) and not k.endswith("prices")}
            groups = units(
                dict(r=z["r"][s]),
                np.arange(len(s)),
                dict(all=s >= 0, single=~a["multi"], change=np.abs(pp["mute"] - pp["base"]) > 0.02),
            )
            costs = {k: (v - y)[:, None] ** 2 for k, v in pp.items()}
            for ref in ("mute", "combat"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitekyanitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
