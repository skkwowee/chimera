"""Round-first spectator calls and paired comparisons for the plant forecast."""

import numpy as np
import pandas as pd
from crocoiteeuclasegalenet16 import OUT, SPLITS, load, target
from crocoiteeuclasejadeeval16 import losses, score
from crocoitefeedscore16 import first


def main():
    b, z, d, plan = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    t = z["t"][s]
    y = target(b, z)
    calls = []
    rows = []
    with np.load(OUT / "crocoiteeuclasegalecompare-local.npz") as f:
        for split in SPLITS:
            val = {}
            for name in ("bare", "strong", "swap", "flip", "line", "joint", "spread"):
                k = split + "_" + name + "_"
                p = f[k + "plant"]
                for cut in (0.35, 0.5, 0.65, 0.8):
                    ix = first(r, t, p >= cut, p)
                    if not len(ix):
                        continue
                    hits = ix[y[ix]]
                    miss = ix[~y[ix]]
                    lag = z["plant"][s[hits]] - t[hits]
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            cut=cut,
                            n=len(ix),
                            mean=p[ix].mean(),
                            hits=len(hits),
                            false=len(miss),
                            lead_s=np.median(lag) / 64,
                        )
                    )
                    if name == "strong" and split == "strict" and cut == 0.65:
                        for h in (hits[0], miss[0]):
                            print(ids[r[h]], t[h], p[h], z["plant"][s[h]] - t[h])
                val[name] = losses(y.astype(float), p)
            score(rows, d, {"all": plan["all"]}, split, "plant", val, ["plant", "log"], "strong")
            v = {
                name: losses(b["win"], f[split + "_strong_" + name]) for name in ("direct", "count", "blend", "scaled")
            }
            score(rows, d, {"all": plan["all"]}, split, "price", v, ["win", "log"], "direct")
    for key, table in [("plant", rows), ("alarms", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasegale" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
