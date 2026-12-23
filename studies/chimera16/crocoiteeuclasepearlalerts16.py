"""At the observed follow-up landmark, predict whether its shooter dies next."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlscore16 import OUT, SPLITS, load, losses, path, score, units
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    with np.load(path("refresh")) as f:
        a = dict(f)
    n = a["newer"]
    ids, r = np.unique(z["r"][b["s"]][n], return_inverse=True)
    t = z["t"][b["s"]][n]
    y = a["y"]
    rows = []
    calls = []
    plan = units(dict(r=ids), r, dict(all=r >= 0, choice=a["swap"], early=a["time"] >= 96, late=a["time"] < 96))
    for split in SPLITS:
        k = split + "_"
        values = {j[len(k) :]: v for j, v in a.items() if j.startswith(k)}
        costs = {j: losses(y.astype(float), v) for j, v in values.items()}
        score(rows, d, plan, split, "refresh", costs, ["brier", "log"], "fresh")
        for name, v in values.items():
            for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                ix = first(r, t, v >= cut, v)
                if not len(ix):
                    continue
                hit = ix[y[ix]]
                miss = ix[~y[ix]]
                lag = a["lag"]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        cut=cut,
                        total=len(ids),
                        flags=len(ix),
                        forecast=v[ix].mean(),
                        hits=len(hit),
                        false=len(miss),
                        lead=np.median(lag[hit]) * 1000 / 64 if len(hit) else np.nan,
                        over_half=(lag[hit] > 32).sum(),
                    )
                )
                if name == "fresh" and cut == 0.3 and split == "strict":
                    for u in (hit, miss):
                        for h in u[:3]:
                            print(ids[r[h]], t[h], a["slot"][h], a["time"][h], v[h], values["prior"][h], y[h], lag[h])
    for stem, records in dict(alerts=rows, calls=calls).items():
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclasepearl" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
