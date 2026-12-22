"""Gentian. Does the round update need personal assignments?

Use only fixed held forecasts. Compare an equal blend of Access and
Counts with Access, Personal blend and an equal blend using the
wrong teammate. Check against a temperature adjustment of Access
using only its probability. That adjustment scales log odds by 0.95
and gives a simple shrinking control. Report the first material
disagreements with Access in a round. Interpret as forecast residuals,
without making causal attribution. Exploratory development only.
"""

import numpy as np
import pandas as pd
from camelliacue16 import all_kills
from gentianprice16 import OUT, SPLITS, development, evaluate, first
from rotateroute16 import bootstrap
from scipy.special import expit, logit


def main():
    d = development()[0]
    data = all_kills()
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"gentianprice-{s}-local.npz") as f:
            ix = f["idx"]
            np.testing.assert_array_equal(f["kills"], data[ix])
            pred = {k: f[k] for k in ("access", "counts", "mix", "swap", "hazard")}
        r, tick, _, _ = data[ix].T
        entry = d.iloc[r].reset_index(drop=True)
        y = entry.win.to_numpy(float)
        base = pred["access"]
        pred["shrink"] = expit(0.95 * logit(base.clip(1e-7, 1 - 1e-7)))
        for key in ("counts", "swap", "hazard"):
            pred[key + "_mix"] = (base + pred[key]) * 0.5
        model = "counts_mix"
        tests = [(p, model) for p in ("access", "counts", "swap_mix", "mix", "hazard_mix", "shrink")]
        b = np.arange(len(r))
        for scope, k in (("all", b), ("first", b[first(r, tick, -b)])):
            evaluate(
                rows,
                s,
                "kill",
                scope,
                entry.iloc[k].reset_index(drop=True),
                y[k],
                {p: t[k] for p, t in pred.items()},
                tests,
                np.ones(len(k)),
            )
        delta = pred[model] - base
        for scope, where in (("rise", delta >= 0.05), ("fall", delta <= -0.05), ("either", abs(delta) >= 0.05)):
            a = b[where]
            k = a[first(r[a], tick[a], np.abs(delta[a]))]
            if len(k) < 12:
                continue
            direction = np.sign(delta[k])
            movement = (y[k] - base[k]) * direction
            stats = bootstrap(d, r[k])(movement)
            rows.append(
                dict(
                    split=s,
                    policy="kill",
                    scope=scope,
                    task="residual",
                    ref="access",
                    model=model,
                    n=len(k),
                    obs=y[k].mean(),
                    base_mean=base[k].mean(),
                    mean=pred[model][k].mean(),
                    **stats,
                )
            )
            if s == "strict":
                print(scope, len(k), base[k].mean(), pred[model][k].mean(), y[k].mean(), stats)
                for result in (True, False):
                    h = k[(movement > 0) == result]
                    if not len(h):
                        continue
                    a = h[np.argmax(abs(delta[h]))]
                    print(
                        entry.pair.iat[a],
                        entry["map"].iat[a],
                        entry["round"].iat[a],
                        data[ix[a]],
                        base[a],
                        pred[model][a],
                        y[a],
                    )
    pd.DataFrame(rows).to_csv(OUT / "gentianmix.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
