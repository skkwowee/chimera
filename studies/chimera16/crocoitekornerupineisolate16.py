"""Same-width ablations with and without the opening killer anchor."""

import numpy as np
import pandas as pd
from crocoitehambergiteinfo16 import NAMES, OUT, loss, score, units
from crocoitekornerupinecause16 import FILE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q = a["q"]
        valid = a["available"][q]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=valid, unseen=valid & ~a["told"]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: loss(a["y"], a[k]) for k in a.files if k.startswith(key)}
            for ref in ("shot", "mute", "zero"):
                score(rows, d, groups, split, ref, pp, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupineisolate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
