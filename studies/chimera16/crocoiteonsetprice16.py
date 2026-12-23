"""At injury report, price the forecast two-second casualty count.
Baseline includes shooter and victim, pre-hit resource and route
summaries. The damage arm additionally receives the reported amount,
never future health or death labels. Integrate individual risks as
independent Bernoulli draws. Compare projected response features
trained only on realized training actions. Arrival and return are
not proof of causation.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import price
from crocoitebuylinear16 import models, rotate
from crocoiteonsethead16 import FILE
from crocoiteonsetnet16 import rays
from crocoiteonsetscore16 import at, data, g, m, masks, plans, scores, targets


def state(d, z):
    a = at(z, -1)
    w = dict(z, clear=rays(z)[:, :, :, :, 0], x=np.repeat(a[:, None], 3, 1), dmg=np.zeros(len(a)))
    x = models(d, w)["clock"]
    sign = (z["j"] < 5) * 2 - 1
    amount = z["dmg"] / 100
    fatal = z["dmg"] >= a[np.arange(len(a)), z["j"], 5]
    return dict(lean=x, report=np.c_[x, amount * sign, fatal * sign])


def margin(death):
    prob = np.zeros((len(death), 11))
    prob[:, 5] = 1
    for i, v in enumerate(death.T):
        prob = prob * (1 - v[:, None]) + np.roll(prob, 1 if i >= 5 else -1, axis=1) * v[:, None]
    np.testing.assert_allclose(prob.sum(1), 1, atol=2e-6)
    return prob


def actions(z, v, yaw):
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    ally = (np.arange(10) // 5 == z["j"][:, None] // 5) & (np.arange(10) != z["j"][:, None])
    p = scores(v, yaw)

    def gap(j, mask):
        return (p[:, :, j] * sign * mask * z["live"]).sum(1)

    return np.c_[gap(0, ally), gap(1, ally), gap(2, ally), gap(4, ally), gap(2, ~ally)]


def main():
    d, z, bank = data(FILE)
    x = state(d, z)
    units, yaw = masks(z)
    scopes = plans(z, z["live"].any(1))
    scopes["held"] = plans(z, units["held"].any(1))["round"]
    y = targets(z)[0].astype(float)
    death = y[:, :, 3] * z["live"]
    delta = death[:, 5:].sum(1) - death[:, :5].sum(1)
    win = d.win.to_numpy()[z["r"]].astype(float)
    obs = actions(z, y, yaw)
    rows = []
    peer = rotate(z["live"])
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {k.removeprefix(split + "_"): v for k, v in bank.items() if k.startswith(split + "_")}
        prob = {k: margin(a[:, :, 3]) for k, a in pred.items()}
        for arm, v in x.items():
            cost, direct = price(v, win, delta, cv)
            out = {k: (p * cost).sum(1) for k, p in prob.items()}
            out["direct"] = direct
            act = actions(z, pred["full"], yaw)
            wrong = actions(z, pred["full"][np.arange(len(win))[:, None], peer], yaw)
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(v, tr)
                n = train.shape[1]
                b = m.logistic(np.c_[train, 4 * delta[tr], obs[tr] * 2], win[tr], penalty=120)
                logit = (st(v[te]) @ b[:n])[:, None] + 4 * np.arange(-5, 6) * b[n]
                for name, f in (("response", act), ("rotated", wrong)):
                    s = m.expit(logit + (2 * f[te] @ b[n + 1 :])[:, None])
                    out.setdefault(name, np.zeros(len(win)))[te] = (s * prob["full"][te]).sum(1)
            for scope, (r, reduce) in scopes.items():
                err = {k: reduce(((v0 - win) ** 2)[:, None]) for k, v0 in out.items()}
                for k, h in err.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            arm,
                            split,
                            scope,
                            k + "_vs_full",
                            ["win"],
                            h,
                            err["full"],
                        )
                if scope == "round":
                    print(arm, split, {k: round(float(s.mean()), 6) for k, s in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
