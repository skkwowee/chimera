"""Round-weighted winner scoring for alternative event-price functions."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigoscore16 import losses, score
from crocoiteeuclasemicaprice16 import FILE, MODES, OUT, SPLITS, load


def main():
    rows = []
    b, z, d, plan = load()
    with np.load(FILE) as a:
        for split in SPLITS:
            for model in ("one", "four"):
                key = split + "_" + model + "_"
                values = {name: losses(b["win"], a[key + name]) for name in MODES}
                for ref in ("base", "volume", "balanced"):
                    score(rows, d, {"all": plan["all"]}, split, model, values, ["win", "nll"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemicaclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
