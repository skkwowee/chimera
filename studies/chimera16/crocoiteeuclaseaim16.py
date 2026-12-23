"""Compare aim shifts with source, timing and movement controls."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclaseturn16 import FILE, NAMES, development, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        q = a["q"]
        y = a["y"]
        step = a["cue"][:, ::4].max(1)
        shot = a["cue"][:, 1::4].max(1)
        active = (step > 0.2) | (shot > 0.2)
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, loud=active, step=step > 0.2, shot=shot > 0.2))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: (a[k].astype(float) - y) ** 2 for k in a.files if k.startswith(key)}
            score(
                rows,
                d,
                units(meta, q, dict(all=q >= 0)),
                split,
                "action",
                {k: pp[k][:, 4:8] for k in ("full", "direct")},
                NAMES[4:8],
                "full",
            )
            del pp["direct"]
            score(rows, d, groups, split, "aim", pp, NAMES, "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaim.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
