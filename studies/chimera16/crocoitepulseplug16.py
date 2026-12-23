"""Does an improved ally hit forecast transfer into round pricing?"""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, price, updated
from crocoitepulseunion16 import FILE, delay, development, g, m, prepare, sample, setup


def main():
    d, z = development()[0], sample()
    b, use, units = setup(z)
    arms, masks, outcome = prepare(z)
    r, u = np.where(masks["all"])
    x = arms["full"]
    y = outcome[r, u]
    obs = (delay(z, use) <= 128).astype(int)
    base = updated(d, z)[use]
    win = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    margin = MARGIN[deaths(z)]
    rows = []
    with np.load(FILE) as f, np.load(LAW) as h:
        for k in b:
            for bank in (f, h):
                np.testing.assert_array_equal(b[k], bank[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = np.zeros_like(outcome)
            for a0, b0 in zip(tr, te, strict=True):
                train, test = a0[r], b0[r]
                a, st = m.transform(x, train)
                p[r[test], u[test]] = m.expit(st(x[test]) @ m.logistic(a, y[train], penalty=65))
            support = 1 - np.prod(1 - p[use], 1)
            cv = tr[:, use], te[:, use]
            cost, direct = price(base, win, margin, cv)
            all_players = (h[split + "_full"][:, :11] * cost).sum(1)
            v = branch(base, win, sign, obs, 2, cv)
            pred = {"direct": direct, "half": (all_players + direct) / 2}
            for name, prob in (("joint", f[split + "_full"][:, 1]), ("union", support)):
                pred[name] = v[:, 0] * (1 - prob) + v[:, 1] * prob
            pred["mix"] = (pred["union"] + all_players) / 2
            for scope, (rr, reduce) in units.items():
                meta = d.iloc[rr].reset_index(drop=True)
                err = {k: reduce(((p - win) ** 2)[:, None]) for k, p in pred.items()}
                for k, a in err.items():
                    if k != "union":
                        g.summarize(rows, meta, "win", split, scope, k + "_vs_union", ["brier"], a, err["union"])
                g.summarize(rows, meta, "win", split, scope, "half_vs_mix", ["brier"], err["half"], err["mix"])
                if scope == "round":
                    print(split, {k: round(float(a.mean()), 7) for k, a in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulseplug.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
