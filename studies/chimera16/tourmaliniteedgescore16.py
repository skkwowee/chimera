"""Tourmalinite. Ablate message assignment, timing and side.

All feature columns held fixed during these retraining controls.
Compare a defender's actual spatial weighting of live teammates and
the estimate of immediate rival threat against uniform averages.
Primary strict count Brier. Secondary win, action and site outcomes.
Solo keeps within-player histories. All inference spectator only.
"""

import numpy as np
import pandas as pd
from tourmaliniteedge16 import MAIN, SPLITS, TEST, path
from tourmalinitenet16 import path as route
from tourmaliniteprice16 import OUT, bank, bootstrap, common, counts, development, prices, read, score


def main():
    z = bank()
    design = common(z)
    stat = bootstrap(development()[0], z["r"])
    truth = counts(z["ten_live"], z["ten_y"][:, :, 2].astype(float), z["side"])
    rows = []
    for s in SPLITS:
        _, rate = prices(z, s, design)
        _, late = prices(z, s, design, (3, 4, 5, 9, 10, 11))
        first = read(z, route(s, "route"))
        prior = score(z, first, truth, rate, late)
        allp = dict(route=prior)
        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            if k == "solo" and s == "strict":
                np.testing.assert_array_equal(p, read(z, route(s, k)))
            allp[k] = score(z, p, truth, rate, late)
        for key in ("route", "mean", "rival", "ally"):
            for ref, x in allp.items():
                if key == ref or (key != "route" and ref not in ("mean", "solo")):
                    continue
                for task, b in x.items():
                    a = allp[key][task]
                    if task in ("win", "project"):
                        b = (b - z["win"]) ** 2
                        a = (a - z["win"]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            task=task,
                            model=key,
                            ref=ref,
                            n=len(a),
                            base=b.mean(),
                            score=a.mean(),
                            **stat(b - a),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tourmaliniteedgescore.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
