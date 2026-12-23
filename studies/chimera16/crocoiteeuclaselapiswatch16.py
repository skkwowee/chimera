"""Spectator alerts for a two-second casualty advantage on the killer's side."""

import numpy as np
import pandas as pd
from crocoiteeuclaselapislaw16 import FILE, OUT, SIDE, SPLITS
from crocoiteeuclaselapisscore16 import load
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    i = np.arange(len(s))
    p = b["killer"]
    fav = -SIDE[p]
    actual = (b["y"].any(2) @ SIDE) * fav
    lag = np.where(b["alive"], b["lag"], 129)
    traded = lag[i, p] <= 128
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            for mode in ["actor", "strong", "swing"]:
                v = a[split + "_" + mode][:, 10:21]
                prob = (v * (np.arange(-5, 6) * fav[:, None] > 0)).sum(1)
                for cut in (0.2, 0.3, 0.4):
                    ix = first(r, t, prob >= cut, prob)
                    hit = ix[actual[ix] > 0]
                    miss = ix[actual[ix] <= 0]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            alerts=len(ix),
                            coverage=len(ix) / len(np.unique(r)),
                            forecast=prob[ix].mean(),
                            observed=len(hit) / len(ix),
                            hits=len(hit),
                            false_alerts=len(miss),
                            even=(actual[miss] == 0).sum(),
                            worse=(actual[miss] < 0).sum(),
                            answered=traded[hit].sum(),
                            lead_first=np.median(lag[hit].min(1)) / 64,
                        )
                    )
                    if split == "strict" and mode == "swing" and cut == 0.3:
                        for j in np.r_[hit[:1], hit[traded[hit]][:1], miss[:1]]:
                            print(prob[j], actual[j], np.sort(lag[j])[:4], lag[j, p[j]])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselapiswatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
