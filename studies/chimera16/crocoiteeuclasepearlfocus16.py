"""Evaluate where rotating teammate aim support actually changes a feature."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import PRICE, graph, labels, law, load, losses, score
from crocoiteeuclasepearlfriend16 import FILE as CUE
from crocoiteeuclasepearlfriend16 import OUT
from crocoiteeuclasepearlsupport16 import FILE, MODES, SPLITS
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    rows = []
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    trade, _, _, _, tie = labels(b, z)
    *_, normal, reply, again = graph(b)
    with np.load(CUE) as f:
        changed = (np.abs(f["ally"] - f["rotate"]) > 1e-6).any((1, 2, 3))
        active = (np.abs(f["ally"] - f["blank"]) > 1e-6).any((1, 2, 3))
    print(changed.sum(), active.sum())
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            values = {}
            for mode in MODES:
                k = split + "_" + mode
                v = a[k]
                pred = (v[:, 39:] * f[split + "_volume_price"]).sum(1)
                t, _ = law(a[k + "_seq"], normal | reply | again, reply)
                values[mode] = np.c_[losses(b["win"], pred), (t - trade) ** 2]
            for group, mask in [("price", np.ones_like(tie)), ("event", ~tie)]:
                plan = units(
                    dict(r=ids), r, dict(changed=mask & changed, active=mask & active, unchanged=mask & ~changed)
                )
                col = slice(0, 2) if group == "price" else slice(2, 3)
                score(
                    rows,
                    d,
                    plan,
                    split,
                    group,
                    {k: v[:, col] for k, v in values.items()},
                    ["win", "nll", "trade"][col],
                    "ally",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlfocus.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
