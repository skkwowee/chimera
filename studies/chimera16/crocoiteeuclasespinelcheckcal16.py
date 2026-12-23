"""Check selection-specific calibration with and without round aggregation."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import losses, score
from crocoiteeuclasespinelcal16 import ANGLE, FILE, OUT, SPLITS, load
from crocoitefeedscore16 import first, units


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    with np.load(ANGLE) as f:
        future = f["actual"].reshape(len(r), 50, 4)
        y = f["delayed"].reshape(len(r), 50)
        eligible = f["eligible"].reshape(len(r), 50)
    kill = b["y"].reshape(len(r), 50).astype(bool)
    rows = []
    watch = []
    n = np.arange(len(r))
    with np.load(FILE) as a:
        for split in SPLITS:
            key = split + "_"
            raw = a[key + "raw"]
            pick = raw.argmax(1)
            live = eligible.any(1)
            risk = raw.max(1)
            highest = first(r, -risk, live, risk)
            mask = np.zeros(len(r), bool)
            mask[highest] = True
            truth = y[n, pick]
            scopes = units(dict(r=ids), r, dict(high=mask, top=live))
            val = {}
            for name in ("raw", "pairs", "top", "round"):
                p = a[key + name]
                assert not p[~eligible].any()
                pred = p[n, pick]
                val[name] = np.c_[losses(truth.astype(float), pred), pred - truth]
                for cut in (0.05, 0.1, 0.15, 0.2, 0.25):
                    ix = first(r, ticks, live & (pred >= cut), pred)
                    if not len(ix):
                        continue
                    hit = ix[truth[ix]]
                    miss = ix[~truth[ix]]
                    lead = 8 * (1 + future[hit, pick[hit]].argmax(1))
                    falls = kill[hit, pick[hit]]
                    watch.append(
                        dict(
                            split=split,
                            mode=name,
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
                    if split == "strict" and cut == 0.15 and name in ("raw", "top"):
                        for j in np.r_[
                            hit[falls][:1],
                            hit[~falls][:1],
                            miss[future[miss, pick[miss], 0]][:1],
                            miss[~future[miss, pick[miss], 0]][:1],
                        ]:
                            print(name, j, pred[j], future[j, pick[j]], kill[j, pick[j]], b["lag"][j, pick[j] // 5])
            score(rows, d, scopes, split, "current", val, ["brier", "log", "bias"], "raw")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespinelcheckcal.csv", index=False, float_format="%.10f")
    pd.DataFrame(watch).to_csv(OUT / "crocoiteeuclasespinelwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
