"""One opportunity per opening. Selection is based only on current estimates."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelcompare16 import FILE, NET, OUT, RISK, THIRD, development, forecasts, loss, sample, score, units


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(RISK) as a, np.load(THIRD) as b, np.load(NET) as f, np.load(FILE) as joint:
        q = a["q"]
        for split in ("strict", "teams", "maps"):
            truth, pp = forecasts(a, b, f, joint, split)
            ix = np.flatnonzero(a[split + "_risk"] >= 0.4)
            ix = ix[np.unique(q[ix], return_index=True)[1]]
            first = np.zeros(len(q), bool)
            first[ix] = True
            groups = units(dict(r=z["r"][a["s"]]), q, dict(first=first, start=a["j"] == 0))
            assert first.sum() == len(np.unique(q[ix]))
            score(
                rows,
                d,
                groups,
                split,
                "duel",
                {k: loss(v, truth) for k, v in pp.items()},
                ["joint", "nll", "both", "neither", "marginal"],
                "strong",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelfirst.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
