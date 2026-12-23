"""Hold the same landmarks, team prices and geometry fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import BASE, BOARD, NAMES, common, costs, load, score, targets
from crocoiteeuclaseindigoshrink16 import FILE, MODES, OUT, SPLITS


def main():
    rows = []
    b, z, d, plan = load()
    truth = targets(b)
    with np.load(FILE) as a, np.load(BASE) as c, np.load(BOARD) as f:
        for split in SPLITS:
            key = split + "_"
            pp = {k: common(a[key + k]) for k in MODES}
            pp["project"] = common(c[key + "project"])
            values = {k: costs(b, truth, v, f[key + "base_table"]) for k, v in pp.items()}
            for k, v in pp.items():
                print(split, k, *v[:, 21:25].mean(0).round(5))
            score(rows, d, plan, split, "shrink", values, NAMES, "project")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigoreg.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
