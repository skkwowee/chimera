"""Ray errors on observed survivor pairs only, separate from casualty forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseopalscore16 import score
from crocoiteeuclasezinciteaction16 import FILE as DATA
from crocoiteeuclasezinciteaction16 import OUT, load
from crocoiteeuclasezinciteclean16 import FILE as RAY


def paircost(pred, y, mask):
    totals = mask.sum((1, 2)).clip(1)
    return (((pred - y.astype(float)) ** 2 * mask).sum((1, 2)) / totals)[:, None]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(DATA) as f:
        q = dict(f)
    with np.load(RAY) as f:
        bank = dict(f)
    np.testing.assert_array_equal(q["forward"], bank["forward"])
    rows = []
    for k, t in enumerate((8, 16, 32)):
        now = q["static"]
        truth = q["truth"][:, :, :, k]
        valid = q["eligible"][:, :, :, k]
        for name, mask in dict(all=valid, hidden=valid & ~now, clear=valid & now).items():
            plan = units(dict(r=ids), r, {name: mask.any((1, 2))})
            v = {key: paircost(p[:, :, :, k], truth, mask) for key, p in bank.items()}
            v["hold"] = paircost(now, truth, mask)
            v["blend"] = paircost(0.5 * q["forward"][:, :, :, k] + 0.5 * now, truth, mask)
            score(rows, d, plan, "tick" + str(t), "ray", v, ["error"], "forward")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezincitesight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
