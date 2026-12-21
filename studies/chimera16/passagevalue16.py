"""Round win from a five-second exchange and a fifteen-second resolution.

For no-plant terminal branches use their winner. Fit the residual round
prediction on other training examples given the observed branches.
Integrate over all forecast branches at held clocks. A product control
keeps the late and early marginal probabilities but breaks their pairing.
Direct uses the same late value model and direct late-event probabilities.
For time controls the earlier five-second round estimate is frozen.
"""

import numpy as np
import pandas as pd
from breachgrid16 import grid
from breachvalue16 import changes, verdict
from commitjoint16 import data, fitlog
from history16 import OUT, development, load_forecasts
from leanclock16 import weights
from passageflow16 import ACCESS, labels
from passagegrid16 import read
from pressmatch16 import compare
from replymix16 import load
from scipy.special import expit
from volleyfirst16 import folds


def score(frame, y, pred, pairs, split):
    w = weights(frame)
    return [
        dict(task="pre", split=split, model=key, ref=ref, **compare(frame, y, pred[ref], pred[key], w))
        for key, ref in pairs
    ]


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    t = read()
    r = t["r"]
    b = grid()
    g, _ = data()
    np.testing.assert_array_equal(r, b["r"])
    np.testing.assert_array_equal(r, g["r"])
    y = t["win"]
    x = t["base"]
    truth = labels(t)
    unresolved = truth[:, 2:].sum(1) == 0
    impact = changes(g)
    k = x.shape[1]
    j = k + impact.shape[2]
    u = np.arange(len(r))
    extra = impact[u, b["code"]]
    compact = np.c_[x, 3 * truth[:, 1]]
    train = np.c_[x, extra, ACCESS[b["state"]], 3 * truth[:, 1]]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        before = load("breachvalue", split, ix)
        mass = load("breachgrid", split, ix)
        early = load("breachflow", split, ix)
        late = load("passageflow", split, ix)
        pred = {k: before[k] for k in ["state", "pressure", "sets"]}
        pred["early"] = before["full"]
        paths = ["full", "product", "direct", "late", "attack", "separate"]
        pred.update({key: np.zeros(len(ix)) for key in paths})
        diag = np.zeros(len(ix))
        for it, (a, v) in enumerate(groups):
            tr = a & unresolved
            loc = v[use]
            m = fitlog(train[tr], y[tr])
            beta = m.coef_[0]
            base = x[v] @ beta[:k] + m.intercept_[0]
            shift = impact[v] @ beta[k:j]
            val = base[:, None, None] + shift[:, :, None] + ACCESS @ beta[j:-1]
            payoff = np.stack([expit(val), expit(val + 3 * beta[-1]), np.zeros_like(val), np.ones_like(val)], axis=3)
            z = late["table"][loc]
            q = early["table"][loc]
            p = mass["pressure"][loc]
            joint = p[:, :, None] * q
            norm = (joint[:, :, :, None] * z).sum((1, 2))
            np.testing.assert_allclose(norm, late["full"][loc], atol=2e-7)
            given = (payoff * z).sum(3)
            pred["full"][loc] = (joint * given).sum((1, 2))
            pred["attack"][loc] = (mass["attack"][loc, :, None] * q * given).sum((1, 2))
            shared = (payoff * joint[:, :, :, None]).sum((1, 2))
            pred["product"][loc] = (shared * late["full"][loc]).sum(1)
            pred["separate"][loc] = (shared * late["direct"][loc]).sum(1)
            verify = payoff[np.arange(v.sum()), b["code"][v], b["state"][v], truth[v].argmax(1)]
            diag[loc] = verify
            np.testing.assert_allclose(verify[unresolved[v]], m.predict_proba(train[v & unresolved])[:, 1], atol=1e-10)
            m = fitlog(compact[tr], y[tr])
            beta = m.coef_[0]
            raw = x[v] @ beta[:-1] + m.intercept_[0]
            pay = np.c_[expit(raw), expit(raw + 3 * beta[-1]), np.zeros(len(raw)), np.ones(len(raw))]
            for key, src in [("late", "full"), ("direct", "direct")]:
                pred[key][loc] = (pay * late[src][loc]).sum(1)
            if it % 25 == 0:
                print(split, it, flush=True)
        assert all(((p > 0) & (p < 1)).all() for p in pred.values())
        np.savez(OUT / f"passagevalue-{split}-local.npz", r=ix, **pred)
        pairs = [("full", key) for key in pred if key != "full"] + [
            ("late", "early"),
            ("late", "direct"),
            ("direct", "state"),
        ]
        frame = d.iloc[ix]
        rows.extend(score(frame, y[use], pred, pairs, split))
        rows.append(
            dict(
                task="known_labels",
                split=split,
                model="diagnostic",
                ref="full",
                **compare(frame, y[use], pred["full"], diag, weights(frame)),
            )
        )
        if split in ("maps", "teams"):
            for row in verdict(dev, split, ix, pred, pairs):
                rows.append(dict(task="all", **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passagevalue.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
