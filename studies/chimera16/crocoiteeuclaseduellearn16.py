"""Train count-to-win updates on realized next-second casualties inside
each training fold. Compare integration and a plug-in mean on held rounds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelcompare16 import OUT, development, sample, score, units
from crocoiteeuclaseduelmatch16 import FILE
from crocoitephenakitefit16 import g, m
from crocoitephenakitescore16 import PRICE, STATE, odds
from scipy.special import expit


def curve(left, right):
    return np.column_stack([left, right, left > 0, right > 0, left * right, left > right, right > left]).astype(float)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(STATE) as st, np.load(PRICE) as pr:
        s, q, j = a["s"], a["q"], a["j"]
        for f in (st, pr):
            np.testing.assert_array_equal(f["s"], s)
        y = pr["y"][q]
        state = st["state"][q, j]
        hp = st["hp"]
        delta = (hp[q, j] - hp[q, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
        dead = a["dead"].reshape(-1, 2, 5).sum(2)
        left, right = np.indices((6, 6)).reshape(2, -1)
        actual = curve(*dead.T)
        cells = curve(left, right)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, hot=a[key + "risk"][:, 0] >= 0.4))
            direct = np.zeros(len(q))
            table = np.zeros((len(q), 36))
            for train, test in zip(tr[:, s[q]], te[:, s[q]], strict=True):
                if not test.any():
                    continue
                x, transform = m.transform(state, train)
                direct[test] = transform(state[test]) @ m.logistic(x, y[train], penalty=120)
                extra, tf = m.transform(actual, train)
                beta = m.logistic(np.c_[x, extra[:, 1:]], y[train], penalty=120)
                table[test] = (transform(state[test]) @ beta[: x.shape[1]])[:, None] + tf(cells)[:, 1:] @ beta[
                    x.shape[1] :
                ]
            combat = odds(pr[key + "combat"])[q] + delta
            out = dict(base=expit(direct), combat=expit(combat), frozen=expit(table[:, 0]))
            for mode in ("mix", "strong", "ind", "joint", "one", "high", "depend", "freeze"):
                p = a[key + "law_" + mode].reshape(len(q), 36).astype(float)
                out[mode] = (p * expit(table)).sum(1)
                out[mode + "_combat"] = (p * expit(combat[:, None] + table - direct[:, None])).sum(1)
                if mode == "mix":
                    out["mean"] = expit((p * table).sum(1))
                    out["point"] = expit(table[np.arange(len(q)), p.argmax(1)])
            costs = {k: ((p - y) ** 2)[:, None] for k, p in out.items()}
            for ref in ("mix", "combat"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduellearn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
