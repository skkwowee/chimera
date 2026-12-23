"""Check the feature maximum and sensitivity to the largest responses."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import PRICE, graph, labels, law, load, losses, score
from crocoiteeuclasequartzalert16 import FILE, SPLITS
from crocoiteeuclasequartzpeak16 import FILE as CUE
from crocoiteeuclasequartzpeak16 import OUT
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    rows = []
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    trade, _, _, _, tie = labels(b, z)
    *_, normal, reply, again = graph(b)
    with np.load(CUE) as f:

        def loud(k):
            return f[k][:, :, :, [1, 5, 7, 11]].max((1, 2, 3))

        peak = loud("ally")
        np.testing.assert_array_equal(peak, loud("rotate"))
        np.testing.assert_array_equal(peak, loud("peak"))
        masks = dict(
            active=peak > 1e-6,
            inactive=peak <= 1e-6,
            strong=peak > 0.1,
            lower=peak <= 0.1,
            middle=(peak > 1e-6) & (peak <= 0.1),
        )
    print({k: int(v.sum()) for k, v in masks.items()})
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            values = {}
            for mode in ("ally", "peak", "blank", "rotate", "old", "any", "swivel"):
                k = split + "_" + mode
                v = a[k]
                pred = (v[:, 39:] * f[split + "_volume_price"]).sum(1)
                t, _ = law(a[k + "_seq"], normal | reply | again, reply)
                values[mode] = np.c_[losses(b["win"], pred), (t - trade) ** 2]
            for group, mask in [("price", np.ones_like(tie)), ("event", ~tie)]:
                plan = units(dict(r=ids), r, {k: mask & v for k, v in masks.items()})
                col = slice(0, 2) if group == "price" else slice(2, 3)
                score(
                    rows,
                    d,
                    plan,
                    split,
                    group,
                    {k: v[:, col] for k, v in values.items()},
                    ["win", "nll", "trade"][col],
                    "blank",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartzfocus.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
