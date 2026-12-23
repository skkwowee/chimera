"""Compare movement models on the same outcomes and winner prices."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoproject16 import FILE, MODES, SPLITS
from crocoiteeuclaseindigoscore16 import BASE, BOARD, NAMES, OUT, common, costs, load, score, targets


def main():
    rows = []
    b, z, d, plan = load()
    truth = targets(b)
    with np.load(FILE) as a, np.load(BASE) as c, np.load(BOARD) as f:
        for split in SPLITS:
            key = split + "_"
            bank = {k: common(a[key + k]) for k in MODES}
            bank["project"] = common(c[key + "project"])
            values = {k: costs(b, truth, v, f[key + "base_table"]) for k, v in bank.items()}
            for ref, others in dict(
                project=list(values), triple=["pad", "swapped", "chance"], shooter=["victim"]
            ).items():
                keys = dict.fromkeys([ref, *others])
                score(
                    rows,
                    d,
                    plan if ref == "project" else {"all": plan["all"]},
                    split,
                    "rays",
                    {k: values[k] for k in keys},
                    NAMES,
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseindigocompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
