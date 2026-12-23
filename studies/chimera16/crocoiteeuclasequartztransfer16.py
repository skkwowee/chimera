"""Compare pooled contact response fits against late-only sibling refits."""

import numpy as np
import pandas as pd
from crocoiteeuclasequartzpath16 import NAMES
from crocoiteeuclasequartzpathscore16 import OUT, SPLITS, load, score, truth, units
from crocoiteeuclasequartzpool16 import FILE, MODES
from crocoiteeuclasequartzteam16 import FILE as TEAM


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    y = truth()
    ix, link = np.where(y[:, :, 0])
    subset = units(dict(r=ids), r[ix], {"contact": np.ones(len(ix), bool)})
    rows = []
    with np.load(FILE) as a, np.load(TEAM) as f:
        for split in SPLITS:
            val = {}
            cond = {}
            for tag, src in (("pool", a), ("late", f)):
                for mode in MODES:
                    p = src[split + "_" + mode].astype(float).reshape(y.shape)
                    val[tag + mode] = ((p - y) ** 2).sum(1)
                    given = p[ix, link, 1:] / p[ix, link, :1].clip(min=1e-15)
                    cond[tag + mode] = (given - y[ix, link, 1:]) ** 2
            for ref in ("poolreact", "poolpad"):
                score(rows, d, {"all": plan["all"]}, split, "joint", val, ["late", *NAMES], ref)
                score(rows, d, subset, split, "given", cond, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartztransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
