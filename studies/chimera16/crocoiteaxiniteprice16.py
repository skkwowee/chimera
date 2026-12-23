"""Round prices after lost sight. Evaluate at the first missing
frame only, maintaining the original fold exclusions."""

import numpy as np
import pandas as pd
from crocoiteaxinitecast16 import FILE as CAST
from crocoiteaxinitecast16 import RAW
from crocoiteaxinitereturn16 import FILE, development, g, sample
from crocoitebondscore16 import OUT, score, units
from crocoitekyaniteprice16 import FILE as PRICE
from crocoitekyaniteprice16 import context, m
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(CAST) as c, np.load(RAW) as b, np.load(PRICE) as f:
        s = a["s"]
        for h in (c, b, f):
            np.testing.assert_array_equal(s, h["s"])
        keep = a["j"] == 1
        q = a["q"][keep]
        np.testing.assert_array_equal(q, c["q"])
        sign = np.where(c["u"] < 5, 1.0, -1.0)
        y = f["y"][q]
        x = context(z, d, 32, s)[1][q]
        now = b["x"][q, c["j"] + 1]
        hp = now[:, :, 5]
        live = hp > 0
        x = np.c_[x, live[:, :5].sum(1), live[:, 5:].sum(1), hp[:, :5].sum(1), hp[:, 5:].sum(1), c["j"], sign]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, double=a["double"][keep]))
        truth = a["y"][keep]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            pp = {"direct": np.zeros(len(q)), "earlier": f[key + "combat"][q]}
            for train, test in zip(tr[:, s[q]], te[:, s[q]], strict=True):
                if not test.any():
                    continue
                xx, st = m.transform(x, train)
                xt = st(x[test])
                pp["direct"][test] = expit(xt @ m.logistic(xx, y[train], penalty=120))
                for kind, start in (("hit", 2), ("kill", 4)):
                    labels = (truth[:, start] - truth[:, start + 1]) * sign
                    beta = m.logistic(np.c_[xx, 4 * labels[train]], y[train], penalty=120)
                    table = expit((xt @ beta[:-1])[:, None] + sign[test, None] * np.array([-1, 0, 1]) * 4 * beta[-1])
                    for mode in ("full", "base", "prior", "static", "direct", "mute"):
                        p, r = a[key + mode][keep][test, start : start + 2].T
                        mass = np.c_[r * (1 - p), r * p + (1 - r) * (1 - p), p * (1 - r)]
                        pp.setdefault(kind + "_" + mode, np.zeros(len(q)))[test] = (table * mass).sum(1)
            score(rows, d, groups, split, "price", {k: (p - y)[:, None] ** 2 for k, p in pp.items()}, ["win"], "direct")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxiniteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
