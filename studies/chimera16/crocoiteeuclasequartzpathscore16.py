"""Evaluate link forecasts unconditionally and response given realized contact.
Only the former can be scored prospectively at the landmark."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import load, score
from crocoiteeuclasequartzpath16 import FILE, LABEL, MODES, NAMES, OUT, SPLITS
from crocoitefeedscore16 import units


def truth():
    with np.load(LABEL) as f:
        late = f["late"]
        y = np.stack([late, *[late & f[k] for k in NAMES]], -1)
    return y.reshape(len(y), 50, 7)


def evaluate(file, modes, refs, suffix):
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    y = truth()
    ix, link = np.where(y[:, :, 0])
    subset = units(dict(r=ids), r[ix], {"contact": np.ones(len(ix), bool)})
    rows = []
    with np.load(file) as f:
        for split in SPLITS:
            val = {}
            conditional = {}
            for mode in modes:
                p = f[split + "_" + mode].astype(float).reshape(y.shape)
                assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
                val[mode] = ((p - y) ** 2).sum(1)
                if mode == "direct":
                    continue
                assert (p[:, :, 1:] <= p[:, :, :1] + 1e-6).all()
                given = p[ix, link, 1:] / p[ix, link, :1].clip(min=1e-15)
                conditional[mode] = (given - y[ix, link, 1:]) ** 2
            for ref in refs:
                score(rows, d, {"all": plan["all"]}, split, "joint", val, ["late", *NAMES], ref)
                score(rows, d, subset, split, "given", conditional, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasequartz" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, ["factor"], "pathscore")
