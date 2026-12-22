"""Labradorite. Active and quiet helpers at three separate clocks.

Use each candidate's prior half-second discharge flag. All other
events join the null. Same-clock comparisons on all eligible cases.
Name alone conditions on realized replies. Series resampling holds
the fitted probabilities fixed. Do not compare clocks as if matched.
"""

import numpy as np
import pandas as pd
from hematitescore16 import bootstrap, development, loss
from hematitescore16 import tasks as base
from hematitescore16 import truth as targets
from kyanitescore16 import read as previous
from labradoriteburst16 import MAIN, OUT, SPLITS, TEST, load, path


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for field in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[field], f[field])
        p = f["pred"].astype(float)
    return np.c_[p, np.zeros((len(p), 40))]


def breakdown(z, a):
    active = z["flags"][:, :, 1] > 0
    prob = a["reply"]
    cols = {
        k: a[k]
        for k in ("reply", "fresh", "secure", "convert", "avenge", "any", "trade", "safe", "finish", "survive", "win")
    }
    return dict(
        cols,
        active=prob * active,
        quiet=prob * ~active,
        early=prob * ~active - a["fresh"],
        active_live=a["survive"] * active,
        quiet_live=a["survive"] * ~active,
        active_safe=a["safe"] * active,
        quiet_safe=a["safe"] * ~active,
        name=prob / prob.sum(1, keepdims=True).clip(min=1e-9),
    )


def tasks(z, p):
    return breakdown(z, base(z, p))


def truth(z):
    return breakdown(z, targets(z))


def main():
    z = load()
    d = development()[0]
    y = truth(z)
    rows = []
    masks = {}
    for age in (0, 16, 32):
        for given in (True, False):
            m = (z["age"] == age) & ((z["code"] < 90) if given else True)
            masks[age, given] = m, bootstrap(d, z["r"][m])
    for s in SPLITS:
        allp = {"burst": tasks(z, read(z, s, "burst"))}
        for key in MAIN[1:] + ("previous", "onebit") + (TEST if s == "strict" else ()):
            p = (
                previous(z, s, "strips" if key == "previous" else "baseline")
                if key in ("previous", "onebit")
                else read(z, s, key)
            )
            allp[key] = tasks(z, p)
        tests = [(k, "burst") for k in allp if k != "burst"] + [
            ("onebit", "previous"),
            ("baseline", "strips"),
            ("baseline", "pulse"),
        ]
        for ref, model in tests:
            for k, b in allp[model].items():
                a = allp[ref][k]
                l1, l2 = loss(y[k], a), loss(y[k], b)
                for age in [32] if ref == "single" else [0, 16, 32]:
                    m, stat = masks[age, k == "name"]
                    rows.append(
                        dict(
                            split=s,
                            ref=ref,
                            model=model,
                            metric=k,
                            age=age,
                            n=m.sum(),
                            obs=y[k][m].sum() / m.sum(),
                            refmean=a[m].sum() / m.sum(),
                            mean=b[m].sum() / m.sum(),
                            base=l1[m].mean(),
                            score=l2[m].mean(),
                            **stat((l1 - l2)[m]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "labradoritescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and age==32 and metric=='reply'").to_string(index=False))


if __name__ == "__main__":
    main()
