"""Replay cut points by deadline. First qualifying forecast per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetwatch16 import first, target
from crocoiteeuclasehelixproject16 import FILE as PROJECT
from crocoiteeuclasehelixscore16 import LAW, OUT, PATH, SPLITS, load


def main():
    rows = []
    b, z, _, _ = load()
    v, reply, lost, lag, delay = target(b)
    s = b["s"]
    rnd = z["r"][s]
    n = len(np.unique(rnd))
    with np.load(LAW) as a, np.load(PATH) as f, np.load(PROJECT) as g:
        for split in SPLITS:
            key = split + "_"
            for mode, x in dict(clock=a[key + "clock"], shift=f[key + "shift"], project=g[key + "project"]).items():
                for label, p, y in [
                    ("half", x[:, 35], lag <= 32),
                    ("second", x[:, 36], lag <= 64),
                    ("full", x[:, 38], lag <= 128),
                    ("later", x[:, 38] - x[:, 36], (lag > 64) & (lag <= 128)),
                    ("lost", x[:, 26:31].sum(1), lost.any(1)),
                ]:
                    for cut in (0.02, 0.05, 0.1) if label == "lost" else (0.15, 0.3, 0.5, 0.65):
                        ids = first(rnd, z["t"][s], p >= cut, p)
                        if not len(ids):
                            continue
                        hit = ids[y[ids]]
                        miss = ids[~y[ids]]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                label=label,
                                cut=cut,
                                n=n,
                                alerts=len(ids),
                                coverage=len(ids) / n,
                                forecast=p[ids].mean(),
                                observed=y[ids].mean(),
                                hits=len(hit),
                                false_alerts=len(miss),
                                no_reply=(lag[miss] > 128).sum(),
                                other_reply=(lag[miss] <= 128).sum(),
                                median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                                over_half=(lag[hit] > 32).sum(),
                            )
                        )
                        if split == "strict" and label == "second" and cut == 0.5:
                            for j in np.r_[hit[:2], miss[:2]]:
                                print(
                                    mode,
                                    round(p[j], 4),
                                    lag[j],
                                    delay[j, reply[j]],
                                    round(x[j, 35], 4),
                                    round(x[j, 38], 4),
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehelixwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
