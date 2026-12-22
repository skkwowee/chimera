"""Vesuvianite. Convert short projections to round-win probabilities.

The conversion trained on actual training exchanges is identical
for all comparisons. Swap only the predicted count distribution,
only the predicted exchange totals, or both. Add an ordinary
material and site logistic and a count model without exchange
terms. Report first opportunity and all pauses. Development only.
"""

import numpy as np
import pandas as pd
from anorthiteconvert16 import calculate, totals
from axiniteprice16 import OUT, bootstrap, common, data, development, interactions, prices, read
from scapolitewalk16 import path as prior
from tourmaliniteprice16 import joint
from vesuvianitewalk16 import SPLITS, path


def log(y, p):
    return -np.log(np.where(y, p, 1 - p).clip(1.0e-8)).mean()


def main():
    z = data()
    x = common(z)
    y = z["win"].astype(float)
    ix = np.lexsort((np.arange(len(y)), z["tick"], z["r"]))
    groups = dict(all=np.arange(len(y)), first=ix[np.r_[True, np.diff(z["r"][ix]) != 0]])
    stats = {k: bootstrap(development()[0], z["r"][m]) for k, m in groups.items()}
    rows = []
    for s in SPLITS:
        direct, rate = prices(z, s, x)
        counts = {}
        actions = {}
        for k in ("fresh", "here", "walk", "rotate", "single") + (("blend", "silent") if s == "strict" else ()):
            p = read(z, prior(s, "walk") if k == "single" else path(s, k))
            counts[k] = joint(z, p)[0]
            actions[k] = totals(z, interactions(z, p))
        # Each outer fold estimates exactly the same costs across these calls.
        model = dict(direct=direct, count=rate(counts["fresh"]))
        model.update({"both_" + k: calculate(z, s, x, q, {k: actions[k]})[k] for k, q in counts.items()})
        model.update({"actions_" + k: v for k, v in calculate(z, s, x, counts["fresh"], actions).items()})
        np.testing.assert_allclose(model["both_fresh"], model["actions_fresh"])
        # Hold out-of-fold price fixed and replace only counts.
        model["counts_single"] = calculate(z, s, x, counts["single"], {"new": actions["fresh"]})["new"]
        model["mean"] = (model["both_single"] + model["both_fresh"]) / 2
        for scope, i in groups.items():
            a = model["both_fresh"][i]
            err = (a - y[i]) ** 2
            for k, b in model.items():
                if k.endswith("_fresh"):
                    continue
                ref = (b[i] - y[i]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=k,
                        n=len(i),
                        mean=a.mean(),
                        outcome=y[i].mean(),
                        score=err.mean(),
                        base=ref.mean(),
                        logloss=log(y[i], a),
                        log_gain=log(y[i], b[i]) - log(y[i], a),
                        **stats[scope](ref - err),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "vesuvianiteexchange.csv", index=False, float_format="%.10f")
    print(out.query("ref=='both_single' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
