"""Replication with cues removed for every spatial comparison."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitelapisfactor16 import FILE, development, sample
from crocoitelapisnet16 import NAMES


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q = a["q"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, unseen=~a["visible"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            losses = {k[len(key) :]: (a[k].astype(float) - a["y"]) ** 2 for k in a.files if k.startswith(key)}
            score(rows, d, groups, split, "pair", losses, NAMES, "mute")
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapistest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
