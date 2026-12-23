"""Is knowing which players die valuable after pricing the same net change?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import losses, score
from crocoiteeuclaselapiscount16 import BOARD, FILE, OUT, SPLITS, load


def main():
    rows = []
    b, z, d, plan = load()
    names = ["base", "late", "survive", "balance", "all", "direct", "count"]
    with np.load(FILE) as a, np.load(BOARD) as c:
        for split in SPLITS:
            key = split + "_"
            values = {
                name + "_" + k: losses(b["win"], a[key + name + "_" + k]) for name in names for k in ["zero", "shot"]
            }
            values["direct"] = losses(b["win"], c[key + "base"])
            for ref in ["base_zero", "base_shot", "balance_zero", "all_zero"]:
                score(rows, d, {"all": plan["all"]}, split, "roster", values, ["win", "nll"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselapisboard.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
