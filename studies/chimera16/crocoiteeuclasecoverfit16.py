"""Learn how current and realized future route pressure relate to winning.
Use expected future access only on the outer test rows, never on training rows."""

import numpy as np
import pandas as pd
from crocoiteeuclasecovermotion16 import FILE, SITE, development, g, sample
from crocoitephenakitefit16 import m
from crocoitephenakitescore16 import OUT, STATE, score, units
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(SITE) as b, np.load(STATE) as st:
        s, q, j, u = a["s"], a["q"], a["j"], a["u"]
        np.testing.assert_array_equal(st["s"], s)
        r, t = np.where(st["ok"][:, 1:])
        y = st["y"][r]
        base = st["state"][r, t]
        groups = units(dict(r=z["r"][s]), r, dict(all=r >= 0))
        now = a["current"][:, 0]
        projected = a["project"][:, 0]
        target = a["target"]
        pick = a["pick"]

        def pressure(v):
            slots = np.zeros((len(s), 3, 2, 2))
            np.add.at(slots, (q, j, u // 5, pick), v)
            values = slots[r, t]
            return np.c_[values.sum(2), values.max(2), (values[:, 0] - values[:, 1]).max(1)]

        initial = pressure(now)
        realized = pressure(target) - initial
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            alive = 1 - b[key + "full"][:, 9]
            simple = a[key + "full"][:, 1]
            rates = dict(
                frozen=now,
                anticipated=alive * simple,
                raw=b[key + "full"][:, 8],
                survival=alive * now,
                motion=simple,
                anchor=alive * (now + projected) / 2,
                reverse=2 * now - alive * simple,
            )
            future = {k: pressure(v) - initial for k, v in rates.items()}
            out = {k: np.zeros(len(r)) for k in [*rates, "base", "site", "trend"]}
            x = np.c_[base, initial]
            trend = pressure(projected) - initial
            for train, test in zip(tr[:, s[r]], te[:, s[r]], strict=True):
                if not test.any():
                    continue
                for name, mat in (("base", base), ("site", x), ("trend", np.c_[x, trend]), ("fit", np.c_[x, realized])):
                    xx, transform = m.transform(mat, train)
                    beta = m.logistic(xx, y[train], penalty=120)
                    if name == "fit":
                        for k, v in future.items():
                            out[k][test] = expit(transform(np.c_[x[test], v[test]]) @ beta)
                    else:
                        out[name][test] = expit(transform(mat[test]) @ beta)
            costs = {k: ((p - y) ** 2)[:, None] for k, p in out.items()}
            for ref in ("base", "anticipated"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecoverfit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
