"""Directional accuracy on retrospective unseen-source subsets."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoitespodumenebearing16 import FILE, NAMES, OUT, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, s, y = a["q"], a["s"], a["y"]
        masks = dict(
            all=q >= 0, step=a["step"], gun=a["gun"], step_clear=a["step"] & a["clear"], gun_clear=a["gun"] & a["clear"]
        )
        groups = units(dict(r=z["r"][s]), q, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}

            def cost(p):
                x = (p - y) ** 2
                return np.c_[x, x[:, 0] + x[:, 1] + x[:, 2]]

            score(rows, d, groups, split, "actor", {k: cost(p) for k, p in pp.items()}, NAMES + ["direction"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenepoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
