"""Hold identity probabilities fixed while replacing the reply probability
or vice versa. No fit, threshold selection or future information."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseindigoscore16 import score
from crocoiteeuclasejasperwatch16 import CUE, NET, OUT, SPLITS, load


def main():
    rows = []
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    i = np.arange(len(r))
    p = b["killer"]
    y = b["y"][i, p]
    many = b["mask"][i, p].sum(1) > 1
    clear = b["x"][i, p, :, 10].any(1)
    plan = units(dict(r=ids), r, dict(all=many, hidden=many & ~clear, seen=many & clear))
    with np.load(NET) as a, np.load(CUE) as f:
        for split in SPLITS:
            key = split + "_"
            base = a[key + "zero"][:, 21:26]

            def cost(m):
                total = m.sum(1)
                assert (total <= 1 + 1e-10).all()
                return np.c_[
                    ((m - y) ** 2).sum(1) + (total - y.sum(1)) ** 2,
                    -np.log(((m * y).sum(1) + (1 - total) * (1 - y.sum(1))).clip(min=1e-15)),
                ]

            def combine(freq, who):
                q = freq.sum(1, keepdims=True) * who / who.sum(1, keepdims=True)
                np.testing.assert_allclose(q.sum(1), freq.sum(1))
                return cost(q)

            for mode, bank in [("fire", a), ("shot", f), ("step", f)]:
                other = bank[key + mode][:, 21:26]
                values = dict(base=cost(base), full=cost(other), freq=combine(other, base), who=combine(base, other))
                for ref in ("base", "full"):
                    score(rows, d, plan, split, mode, values, ["joint", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejasperhybrid.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
