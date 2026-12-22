"""Ilmenite. Clock first versus name first on +16 new responses.

Use summed Brier over eligible slot labels and null. Include active
helpers in ordinary replies. Fresh requires past silence and a full
half-second before first shot. No conditional selection for the main
result. Given is a separate conditional role diagnostic. Other clocks
use their own risk sets. Compare the previous Hematite estimates at
+16 only. Series resampling keeps fitted probabilities fixed.
"""

import numpy as np
import pandas as pd
from hematiteclock16 import path as old
from hematitescore16 import bootstrap, development, loss, tasks, truth
from ilmenitenet16 import MAIN, OUT, SPLITS, TEST, load, path


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for field in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[field], f[field])
        p = f["pred"].astype(float)
    return np.c_[p, np.zeros((len(p), 40))]


def past(z, s, k, m):
    with np.load(old(s, k)) as f:
        for field in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[field][m], f[field])
        p = np.zeros((len(m), 132))
        p[m] = f["pred"]
    return p


def main():
    z = load()
    d = development()[0]
    y = truth(z)
    rows = []
    masks = {}
    for age in (0, 16, 32):
        for given in (True, False):
            m = (z["age"] == age) & (z["fresh"] if given else True)
            masks[age, given] = m, bootstrap(d, z["r"][m])
    for s in SPLITS:
        main = tasks(z, read(z, s, "split"))
        for ref in MAIN[1:] + ("old_cover", "old_deaf") + (TEST if s == "strict" else ()):
            legacy = ref.startswith("old_")
            p = past(z, s, ref[4:], z["age"] == 16) if legacy else read(z, s, ref)
            other = tasks(z, p)
            for k, b in main.items():
                if k in ("bearing", "unmasked"):
                    continue
                if ref == "rare" and k not in (
                    "fresh",
                    "second",
                    "secure",
                    "convert",
                    "avenge",
                    "fresh_any",
                    "given",
                    "win",
                ):
                    continue
                if ref == "winner" and k != "win":
                    continue
                a = other[k]
                l1, l2 = loss(y[k], a), loss(y[k], b)
                for age in [16] if legacy or ref == "single" else [0, 16, 32]:
                    m, stat = masks[age, k == "given"]
                    rows.append(
                        dict(
                            split=s,
                            ref=ref,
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
    out.to_csv(OUT / "ilmenitescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and age==16 and metric=='fresh'").to_string(index=False))


if __name__ == "__main__":
    main()
