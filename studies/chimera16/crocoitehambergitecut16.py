"""Compare restricted and unrestricted bearings."""

import numpy as np
import pandas as pd
from crocoitehambergiteinfo16 import NAMES, OUT, development, loss, sample, score, units
from crocoitehambergiterange16 import FILE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q = a["q"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, unseen=~a["told"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: loss(a["y"], a[k]) for k in a.files if k.startswith(key)}
            for ref in ("mute", "near"):
                score(rows, d, groups, split, ref, pp, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitehambergitecut.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
