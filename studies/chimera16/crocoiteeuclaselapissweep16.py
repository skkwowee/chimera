"""Compare the fully integrated exchange forecasts after auxiliary training."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import NAMES, common, costs
from crocoiteeuclaselapislaw16 import FILE as CHECK
from crocoiteeuclaselapisscale16 import FILE, MODES, OUT, SPLITS
from crocoiteeuclaselapisscore16 import BOARD, load, score, targets


def main():
    b, z, d, plan = load()
    y = targets(b)
    rows = []
    with np.load(FILE) as a, np.load(CHECK) as c, np.load(BOARD) as f:
        for split in SPLITS:
            key = split + "_"
            np.testing.assert_array_equal(a[key + "mid"], c[key + "swing"])
            values = {name: costs(b, y, common(a[key + name]), f[key + "base_table"]) for name in MODES}
            values["actor"] = costs(b, y, common(c[key + "actor"]), f[key + "base_table"])
            for ref in ["actor", "one", "mid"]:
                score(rows, d, {"all": plan["all"]}, split, "integrated", values, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselapissweep.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
