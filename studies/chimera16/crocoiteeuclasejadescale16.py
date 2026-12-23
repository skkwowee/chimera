"""Development sensitivity to magnitude of within-count and direct shifts."""

import numpy as np
import pandas as pd
from crocoiteeuclasejadeeval16 import OUT, PRED, SPLITS, load, losses, score
from scipy.special import expit, logit


def shift(base, p, q, scale):
    a, c, d = [logit(x.clip(1e-6, 1 - 1e-6)) for x in (base, p, q)]
    return expit(a + (scale * (c - d)).clip(-1.5, 1.5))


def main():
    b, z, d, plan = load()
    rows = []
    with np.load(PRED) as f, np.load(OUT / "crocoiteeuclasejadeproxy-local.npz") as g:
        for split in SPLITS:
            k = split + "_"
            base = f[k + "base"]
            agate = f[k + "agate"]
            vals = dict(base=base, agate=agate)
            for key in ("instant", "sharp", "distance", "swap", "wrong", "exposure", "pad"):
                for scale in (2, 4, 8, 16):
                    vals[key + str(scale)] = shift(base, g[k + key], base, scale)
            for key in ("rich", "site", "contact", "motion", "cue", "kit", "past"):
                vals[key] = shift(agate, f[k + "direct_" + key], f[k + "bare"], 1)
                vals["half_" + key] = shift(agate, f[k + "direct_" + key], f[k + "bare"], 0.5)
            costs = {j: losses(b["win"], v) for j, v in vals.items()}
            for ref in ("agate", "instant4"):
                score(rows, d, {"all": plan["all"]}, split, "scale", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejadescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
