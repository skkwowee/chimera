"""Price the disjoint exchange outcomes vs a ten-player margin.
Distinguish trades from other double deaths at fixed duel result.
Separately price support as a binary outcome. Integrate probabilities
only from categorical forecasts, never from independent logits.
"""

import numpy as np
import pandas as pd
from crocoitepulselaw16 import FILE as LAW
from crocoitepulselaw16 import outcomes as deaths
from crocoitepulsepath16 import FILE, development, g, outcomes, sample
from crocoitepulseprice16 import MARGIN, m, price, setup, updated


def branch(x, y, sign, classes, n, cv):
    labels = np.eye(n)[:, 1:]
    values = np.zeros((len(y), n))
    for tr, te in zip(*cv, strict=True):
        a, st = m.transform(x, tr)
        fit = np.c_[a, 4 * sign[tr, None] * labels[classes[tr]]]
        beta = m.logistic(fit, y[tr], penalty=120)
        values[te] = m.expit((st(x[te]) @ beta[: 1 - n])[:, None] + 4 * sign[te, None] * np.r_[0, beta[1 - n :]])
    return values


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    code = outcomes(z)
    margin = MARGIN[deaths(z)]
    rows = []
    with np.load(FILE) as f, np.load(LAW) as h:
        for k in b:
            for bank in (f, h):
                np.testing.assert_array_equal(b[k], bank[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            all_players = (h[split + "_full"][:, :11] * cost).sum(1)
            p = f[split + "_full"]
            help_prob = p[:, 1]
            both = p[:, 3]
            trade = p[:, 2]
            lost = p[:, 4]
            hit = p[:, 5]
            four = np.c_[1 - lost - hit + both, lost - both, hit - both, both]
            five = np.c_[four[:, :3], both - trade, trade]
            assert five.min() > -1e-6
            np.testing.assert_allclose(five.sum(1), 1, atol=1e-6)
            support = np.c_[1 - help_prob, help_prob]
            pred = {"direct": direct, "all": all_players, "half": (direct + all_players) / 2}
            for name, obs, mass in (
                ("duel", np.minimum(code % 5, 3), four),
                ("trade", code % 5, five),
                ("help", code // 5, support),
            ):
                pred[name] = (branch(x, y, sign, obs, mass.shape[1], cv) * mass).sum(1)
                pred[name + "mix"] = (pred[name] + direct) / 2
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(((p - y) ** 2)[:, None]) for k, p in pred.items()}
                for k, v in a.items():
                    if k != "half":
                        g.summarize(rows, meta, "round", split, scope, k + "_vs_half", ["win"], v, a["half"])
                g.summarize(rows, meta, "round", split, scope, "duel_vs_trade", ["win"], a["duel"], a["trade"])
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulsebridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
