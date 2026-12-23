"""Compare action sources in direct logistic winner forecasts and in ridge controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordmix16 import OUT, losses, score, units
from crocoiteeuclasedriftlogit16 import SPLITS, TIMES, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("clock")) as f, np.load(store("logit")) as net, np.load(store("live")) as ridge:
        for delay in TIMES:
            k = str(delay) + "_"
            keep = f[k + "live"]
            age = f[k + "age"]
            groups = units(dict(r=ids), r, dict(all=keep, new=keep & (age < delay), quiet=keep & (age == delay)))
            for split in SPLITS:
                vals = {}
                for name in ("hp", "flags", "react", "sight", "stale"):
                    p = net[k + split + "_" + name]
                    vals[name] = losses(b["win"], p)
                    vals["ridge_" + name] = losses(b["win"], ridge[k + split + "_" + name][:, 0].clip(1e-5, 1 - 1e-5))
                score(rows, d, groups, split, str(delay), vals, ["win", "log"], "hp")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedriftwinner.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
