"""Joint responder model with trade timing, competing threats and emissions."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import DATA, NET, OUT, SPLITS, development, evaluate, plans, sample
from crocoiteeuclaseflankteam16 import FILE as TEAM


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(DATA) as data, np.load(NET) as f, np.load(TEAM) as a:
        b = dict(data)
        plan = plans(z, b)
        for split in SPLITS:
            key = split + "_"
            bank = {k[len(key) :]: a[k] for k in a if k.startswith(key)}
            bank.update({k: f[key + k] for k in ("move", "near", "full")})
            evaluate(
                rows,
                d,
                plan,
                b,
                split,
                bank,
                dict(
                    move=["gear", "focus", "core", "team", "rich", "cue"],
                    rich=["core", "shuffled", "step", "shot", "hit", "cue", "full", "near"],
                    cue=["old", "rotate"],
                ),
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflankcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
