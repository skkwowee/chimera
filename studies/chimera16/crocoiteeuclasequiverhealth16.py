"""Round Brier on identical development landmarks, clustered by series."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclasequiverhp16 import SPLITS
from crocoiteeuclasequiverland16 import OUT, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("hp")) as net, np.load(store("land")) as a:
        for lag in (0, 16, 32):
            idx = np.flatnonzero((a["lag"] == lag) & a["first"])
            r = a["r"][idx]
            groups = units(dict(r=r), np.arange(len(r)), dict(all=np.ones(len(r), bool)))
            y = b["win"][q[a["i"][idx]]]
            for split in SPLITS:
                k = split + str(lag) + "_"
                values = {key[len(k) :]: ((net[key] - y) ** 2)[:, None] for key in net if key.startswith(k)}
                for ref in ("hp", "exact", "pivot"):
                    score(rows, d, groups, split, "tick" + str(lag), values, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequiverhealth.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
