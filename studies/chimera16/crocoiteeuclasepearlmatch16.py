"""Compare the same model and forecast deadline at both observation times."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlscore16 import OUT, SPLITS, load, losses, path, score, units


def main():
    b, z, d, _ = load()
    with np.load(path("refresh")) as f:
        a = dict(f)
    q = a["newer"]
    ids, r = np.unique(z["r"][b["s"]][q], return_inverse=True)
    t = z["t"][b["s"]][q]
    y = a["y"]
    plan = units(dict(r=ids), r, dict(all=q >= 0, early=a["time"] >= 96, late=a["time"] < 96))
    rows = []
    rank = []
    with np.load(path("update")) as f:
        for split in SPLITS:
            k = split + "_"
            pred = {j[len(k) :]: f[j] for j in f if j.startswith(k)}
            pred["fresh"] = a[k + "fresh"]
            pred["older"] = a[k + "prior"]
            costs = {j: losses(y.astype(float), v) for j, v in pred.items()}
            for ref in ("after", "moved", "cue", "fresh"):
                score(rows, d, plan, split, "match", costs, ["brier", "log"], ref)
            for name, v in pred.items():
                order = np.lexsort((t, -v))
                ix = order[np.sort(np.unique(r[order], return_index=True)[1])]
                for budget in (50, 100, 200):
                    selected = ix[:budget]
                    lag = a["lag"][selected[y[selected]]]
                    rank.append(
                        dict(
                            split=split,
                            model=name,
                            budget=budget,
                            forecast=v[selected].mean(),
                            hits=len(lag),
                            false=budget - len(lag),
                            lead_ms=np.median(lag) * 1000 / 64,
                        )
                    )
    for stem, records in dict(match=rows, rank=rank).items():
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclasepearl" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
