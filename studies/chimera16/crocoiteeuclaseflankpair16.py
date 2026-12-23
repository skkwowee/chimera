"""Is the damage link informative beyond recent actor-specific damage?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankedge16 import FILE as EDGE
from crocoiteeuclaseflankprice16 import FILE as PRICE
from crocoiteeuclaseflankscore16 import DATA, OUT, SPLITS, development, evaluate, plans, sample, score
from crocoiteeuclaseflankteam16 import FILE as TEAM
from crocoiteeuclaseflankwin16 import losses


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(DATA) as data, np.load(EDGE) as f, np.load(TEAM) as a, np.load(PRICE) as c:
        b = dict(data)
        plan = plans(z, b)
        for split in SPLITS:
            key = split + "_"
            bank = {k[len(key) :]: f[k] for k in f if k.startswith(key)}
            bank.update({k: a[key + k] for k in ("hit", "rich")})
            evaluate(
                rows,
                d,
                plan,
                b,
                split,
                bank,
                dict(rich=list(bank), both=["rotate", "old", "hit"], hit=["combined", "prior"]),
            )
            for name in ("state", "motion"):
                direct, lo, hi = c[key + name].T
                costs = {k: losses(b["win"], lo + v.sum(1) * (hi - lo)) for k, v in bank.items()}
                costs["direct"] = losses(b["win"], direct)
                score(rows, d, {"all": plan[0]["all"]}, split, name, costs, ["win", "nll"], "direct")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflankpair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
