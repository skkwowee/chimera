"""First-opening scores with constant rows and changing training weights."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import OUT, SPLITS, compare, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with (
        np.load(store("land")) as a,
        np.load(store("pool")) as net,
        np.load(store("net")) as old,
        np.load(store("hp")) as hp,
    ):
        ix = a["first"] & (a["lag"] == 0)
        y = old["y"][ix, 0]
        for split in SPLITS:
            k = split + "_"
            vals = {key[len(k) :]: ((net[key] - y) ** 2)[:, None] for key in net if key.startswith(k)}
            p = hp[split + "0_exact"]
            vals["exact"] = ((np.where(a["v"][ix] < 5, p, 1 - p) - y) ** 2)[:, None]
            compare(
                rows,
                d,
                a["r"][ix],
                np.ones(len(y), bool),
                0,
                "opening",
                split,
                vals,
                [(key, "coverpool85") for key in vals if key != "coverpool85"],
                ["winner"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequivermix.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
