"""Compare the fully integrated exchange forecasts after auxiliary training."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import NAMES, common, costs
from crocoiteeuclaseindigoshrink16 import FILE as CHECK
from crocoiteeuclaselapislaw16 import FILE, MODES, OUT, SPLITS
from crocoiteeuclaselapisscore16 import BOARD, load, score, targets


def main():
    b, z, d, plan = load()
    y = targets(b)
    rows = []
    with np.load(FILE) as a, np.load(CHECK) as c, np.load(BOARD) as f:
        for split in SPLITS:
            key = split + "_"
            np.testing.assert_array_equal(a[key + "actor"], c[key + "none"])
            values = {name: costs(b, y, common(a[key + name]), f[key + "base_table"]) for name in MODES}
            score(rows, d, {"all": plan["all"]}, split, "integrated", values, NAMES, "actor")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselapisprocess.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
