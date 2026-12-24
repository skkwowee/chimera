"""First firearm hit after the turn window, retaining all early hits as competing outcomes."""

import numpy as np
import pandas as pd
from crocoiteeuclaserelayread16 import OUT, SPLITS, compare, panel, scopes, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    tests = [
        ("sound", "team"),
        ("soundViasound", "sound"),
        ("soundViawrong", "soundViasound"),
        ("soundViabase", "soundViasound"),
        ("teamViasound", "teamViateam"),
        ("motionViasound", "motion"),
    ]
    with np.load(store("grid")) as n, np.load(store("pair")) as a, np.load(store("chain")) as p:
        r = n["r"][a["i"]]
        for split in SPLITS:
            k = split + "_"
            loss = {key[len(k) :]: (p[key] - p["y"]) ** 2 for key in p if key.startswith(k)}
            for name, mask in scopes(a).items():
                if name in ("quiet", "step", "shot", "multi"):
                    compare(rows, d, r, mask, 0, name, split, loss, tests, ["late", "first", "hit"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserelaytransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
