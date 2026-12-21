"""Direct nonlinear control on the same cutoff information and folds.

Fit one four-outcome histogram booster to all tactical inputs. Normalize
on available outcomes at the deadline. Neither realized access nor the
future casualty labels enter training features. Also test equal pooling
of held forecasts. Use the same residual round payoff as passagevalue16.
"""

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachvalue16 import verdict
from commitjoint16 import fitlog
from history16 import OUT, development, load_forecasts
from passageflow16 import grade, inputs, labels
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from volleyfirst16 import folds


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    t = read()
    r = t["r"]
    f = fields()
    x = inputs(f, t)[0]
    y = t["win"]
    truth = labels(t)
    state = truth.argmax(1)
    compact = np.c_[t["base"], 3 * truth[:, 1]]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        old = load("passageflow", split, ix)
        bank = {key: old[key] for key in ["full", "direct"]}
        pred = np.zeros_like(bank["full"])
        payoff = np.zeros_like(pred)
        for it, (a, b) in enumerate(groups):
            model = HistGradientBoostingClassifier(
                max_iter=53,
                max_leaf_nodes=7,
                min_samples_leaf=40,
                max_bins=48,
                l2_regularization=6,
                learning_rate=0.12,
                early_stopping=False,
                random_state=16,
            )
            model.fit(x[a], state[a])
            test = b[use]
            p = model.predict_proba(x[b])
            p[t["left"][b] <= 15, 0] = 0
            pred[test] = p / p.sum(1, keepdims=True)
            tr = a & (state <= 1)
            m = fitlog(compact[tr], y[tr])
            beta = m.coef_[0]
            raw = t["base"][b] @ beta[:-1] + m.intercept_[0]
            payoff[test] = np.c_[expit(raw), expit(raw + 3 * beta[-1]), np.zeros(len(raw)), np.ones(len(raw))]
            if it % 15 == 0:
                print(split, it, flush=True)
        np.testing.assert_allclose(pred.sum(1), 1)
        bank.update(tree=pred, blend=0.5 * (pred + bank["full"]))
        np.savez(OUT / f"passagetree-{split}-local.npz", r=ix, tree=pred, payoff=payoff)
        frame = d.iloc[ix]
        pairs = [("tree", "direct"), ("tree", "full"), ("blend", "full"), ("blend", "tree")]
        rows.extend(grade(frame, truth[use], bank, pairs, split, "all"))
        comp = load("passagevalue", split, ix)
        win = {key: (payoff * q).sum(1) for key, q in bank.items()}
        np.testing.assert_allclose(win["full"], comp["late"], atol=1e-9)
        win.update(state=comp["state"], early=comp["early"], joint=comp["full"])
        contr = pairs + [("blend", "early"), ("blend", "joint")]
        for row in score(frame, y[use], win, contr, split):
            rows.append(dict(scope="round", **row))
        if split in ["maps", "teams"]:
            for row in verdict(dev, split, ix, win, contr):
                rows.append(dict(task="all_clocks", scope="round", **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passagetree.csv", index=False)
    print(df.query("split=='strict' and task in ['joint','pre']").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
