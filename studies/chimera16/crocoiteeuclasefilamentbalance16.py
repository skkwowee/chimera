"""Preserve side forecasts while updating individual odds with conditional conversion estimates."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", store)
    rows = []

    from scipy.special import expit, logit

    p = read("pair", store)
    c = read("convert", store)
    a, bk = c["forward"], c["reverse"]
    i = p["i"][a]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]

    state = f["state"]
    choice = np.bincount(i) > 1
    for k, _, _ in forecasts(b, src):
        m = f[k + "nowmass"]
        t = p[k + "now"][a] * m[i, 1]
        ct = p[k + "now"][bk] * m[i, 2]
        total = t + ct
        old = t / total.clip(1e-25)
        vals = {}
        for tag in ["original", "now", "motion", "wrong", "help", "fake", "half", "mix"]:
            q = old if tag == "original" else c[k + ("now" if tag == "half" else "help" if tag == "mix" else tag)]
            if tag in ["half", "mix"]:
                q = (old + q) * 0.5
            if tag != "original":
                logits = logit(q.clip(1e-9, 1 - 1e-9))
                lo = np.full(len(r), -50.0)
                hi = -lo
                for _ in range(36):
                    mid = (lo + hi) * 0.5
                    low = np.add.reduceat(total * expit(logits + mid[i]), first) < m[:, 1]
                    lo = np.where(low, mid, lo)
                    hi = np.where(low, hi, mid)
                q = expit(logits + mid[i])
                np.testing.assert_allclose(np.add.reduceat(total * q, first), m[:, 1], atol=1e-7)
            joint = (m[:, 0] - (state == 0)) ** 2 + np.add.reduceat(
                (total * q - p["y"][a]) ** 2 + (total * (1 - q) - p["y"][bk]) ** 2, first
            )

            def marginal(u, v, q=q, total=total, m=m):
                err = np.bincount(i * 10 + u, weights=total * q - p["y"][a], minlength=len(r) * 10)
                err += np.bincount(i * 10 + v, weights=total * (1 - q) - p["y"][bk], minlength=len(r) * 10)
                return (err.reshape(-1, 10) ** 2).sum(1) + (m[:, 0] - (state == 0)) ** 2

            vals[tag] = np.c_[joint, marginal(p["u"][a], p["v"][a]), marginal(p["v"][a], p["u"][a])]
        tests = [(name, "original") for name in vals if name != "original"] + [("now", "motion"), ("help", "fake")]
        compare(rows, d, r, choice, 0, "choice", k[:-1], vals, tests, ["pair", "actor", "victim"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentbalance.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
