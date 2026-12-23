"""Score pair-level events, averaging directed candidates within rounds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseumberprice16 import OUT, score, units
from crocoiteeuclasewakeopen16 import SPLITS, load, store


def main():
    b, z, d, _ = load()
    rows = []
    with np.load(store("open")) as f, np.load(store("curve")) as g:
        i = f["i"]
        ids, r = np.unique(z["r"][b["s"]][i], return_inverse=True)
        masks = dict(
            all=i >= 0,
            persistent=~(f["recent"] | f["veil"]),
            recent=f["recent"],
            veil=f["veil"],
            shooter=f["k"] == b["killer"][i],
        )
        groups = units(dict(r=ids), r, masks)
        for split in SPLITS:
            prefix = split + "_"
            vals = {
                key[len(prefix) :]: (bank[key] - f["y"]) ** 2
                for bank in (f, g)
                for key in bank.files
                if key.startswith(prefix)
            }
            score(rows, d, groups, split, "pair", vals, ["open", "cone", "duel"], "dynamic")
            score(rows, d, dict(all=groups["all"]), split, "linear", vals, ["open", "cone", "duel"], "motion")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewakescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
