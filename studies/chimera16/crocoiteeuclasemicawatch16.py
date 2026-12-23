"""Prospective first alert for the next two deaths forming a direct trade."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load
from crocoiteeuclasemicamark16 import FILE, MODES, OUT, SPLITS
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    trade, streak, times, plan, tie = labels(b, z)
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            for mode in (*MODES, "low"):
                if mode == "low":
                    base = a[split + "_plain"][:, 3, 0]
                    p = base + (a[split + "_strong"][:, 3, 0] - base) / (1 + base / 0.05)
                else:
                    p = a[split + "_" + mode][:, 3, 0]
                for cut in (0.08, 0.12, 0.2):
                    ix = first(r, t, p >= cut, p)
                    hit = ix[trade[ix]]
                    miss = ix[~trade[ix] & ~tie[ix]]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            alerts=len(ix),
                            coverage=len(ix) / len(np.unique(r)),
                            mean=p[ix].mean(),
                            precision=len(hit) / len(ix),
                            hits=len(hit),
                            false=len(miss),
                            ties=tie[ix].sum(),
                            streak=streak[miss].sum(),
                            few=(times[miss, 1] > 128).sum(),
                            first=np.median(times[hit, 0]) / 64,
                            second=np.median(times[hit, 1]) / 64,
                        )
                    )
                    if split == "strict" and cut == 0.12 and mode == "low":
                        for j in np.r_[hit[:2], miss[:2]]:
                            print(p[j], times[j, :2], trade[j], streak[j])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemicawatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
