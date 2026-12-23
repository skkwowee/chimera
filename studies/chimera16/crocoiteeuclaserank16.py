"""Compare replay triage for pair, attacker or casualty."""

import numpy as np
import pandas as pd
from crocoiteeuclaseboots16 import compare, draws
from crocoiteeuclasescore16 import EARLY, FILE, NET, OUT, development, group, models, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(EARLY) as b, np.load(NET) as f:
        w = draws(z, d, a["s"])
        for split in ("strict", "teams", "maps"):
            for goal in ("fresh", "clear"):
                y = a[goal]
                pp = models(a, b, split, goal)
                compare(rows, w, split, goal, y, pp, "event", (100,))
                for col in ("u", "v"):
                    ix = f[col].reshape(-1, 40)
                    alt = {k: group(p, ix) for k, p in pp.items() if k in ("event", "general", "early_model", "base")}
                    compare(rows, w, split, goal + "_" + col, group(y, ix), alt, "event", (100,))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserank.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
