"""Do joint five-second player forecasts improve marginal and count estimates?

Keep the same trained models in each comparison. Reconcile the direct
binary reach and death estimates with the mutually exclusive outcome
estimate by a fixed equal average. Score roster-normalized binary Brier
and square error in the expected number by side, averaged over T and CT.
Use the scheduled development evaluations and exclude unknown labels.
"""

import numpy as np
import pandas as pd
import wakesite16 as site
from history16 import OUT, development
from shoalscore16 import checks
from wakescore16 import before, evaluate


def reconcile(z, a, d, s, rows):
    use = z[s + "_test"].any(0)
    frame = d.iloc[z["r"][use]].reset_index(drop=True)
    live = z["live"][use]
    known = z["known"][use]
    n = len(live)
    target = a["aux"][use, :, :2].astype(float)
    for key in ("fate", "readout", "open"):
        with np.load(site.path(s, key)) as f:
            np.testing.assert_array_equal(f["r"], z["r"][use])
            main = f["actor"][:, :, :2].astype(float)
            other = f["fate"][:, :, [3, 0]].astype(float)
        assert not main[~live].any() and not other[~live].any()
        bank = {}
        for method, p in (("primary", main), ("exclusive", other), ("half", (main + other) * 0.5)):
            e = p - target
            reach, death = (np.square(e).sum(1) / live.sum(1)[:, None]).T
            near, loss = np.square(e.reshape(n, 2, 5, 2).sum(2)).mean(1).T
            bank[method] = dict(reach=reach, death=death, near_count=near, loss_count=loss)
        checks(
            rows,
            s,
            frame,
            "reconcile_" + key,
            bank,
            [("primary", "exclusive"), ("primary", "half"), ("exclusive", "half")],
            known,
        )


def main():
    z, a, b = before.inputs()
    a["fate"] = site.labels(z, b)
    d = development()[0]
    rows = []
    for s in site.SPLITS:
        evaluate(z, a, d, s, rows, site, "wakefit")
        reconcile(z, a, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "wakefit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
