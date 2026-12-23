"""First qualifying pair per round after landmark-only replay filters."""

import numpy as np
import pandas as pd
from crocoiteeuclasetopazreview16 import ANGLE, CAL, CUE, FILE, OUT, PROXY, SPLITS, collect, gates, load
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    with np.load(ANGLE) as f:
        future = f["actual"].reshape(len(r), 50, 4)
        y = f["delayed"].reshape(len(r), 50)
        eligible = f["eligible"].reshape(len(r), 50)
    kill = b["y"].reshape(len(r), 50).astype(bool)
    rows = []
    with np.load(FILE) as a, np.load(PROXY) as f, np.load(CUE) as c, np.load(CAL) as cal:
        filters = gates(c)
        for split in SPLITS:
            key = split + "_"
            prior, _ = collect(a, f, key)
            prior["cal"] = cal[key + "top"]
            for name in ("strong", "single", "cal"):
                for gate, v in filters.items():
                    p = prior[name] * v * eligible
                    pick = p.argmax(1)
                    pred = p.max(1)
                    truth = y[np.arange(len(r)), pick]
                    for cut in (0.05, 0.1, 0.15, 0.2, 0.25):
                        ix = first(r, ticks, pred >= cut, pred)
                        if not len(ix):
                            continue
                        hit = ix[truth[ix]]
                        miss = ix[~truth[ix]]
                        lead = 8 * (1 + future[hit, pick[hit]].argmax(1))
                        falls = kill[hit, pick[hit]]
                        rows.append(
                            dict(
                                split=split,
                                mode=name + "_" + gate,
                                cut=cut,
                                alerts=len(ix),
                                coverage=len(ix) / len(ids),
                                mean=pred[ix].mean(),
                                hits=len(hit),
                                precision=len(hit) / len(ix),
                                early=future[ix, pick[ix], 0].sum(),
                                false=len(miss),
                                killed=falls.sum(),
                                first=np.median(lead) / 64 if len(hit) else np.nan,
                                death=np.median(b["lag"][hit[falls], pick[hit[falls]] // 5]) / 64
                                if falls.any()
                                else np.nan,
                            )
                        )
                        if split == "strict" and cut == 0.15 and gate == "gate":
                            for j in np.r_[
                                hit[falls][:1],
                                hit[~falls][:1],
                                miss[future[miss, pick[miss], 0]][:1],
                                miss[~future[miss, pick[miss], 0]][:1],
                            ]:
                                print(
                                    name,
                                    j,
                                    pick[j],
                                    pred[j],
                                    future[j, pick[j]],
                                    kill[j, pick[j]],
                                    b["lag"][j, pick[j] // 5],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetopazwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
