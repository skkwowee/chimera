"""Teach the preplant value model using future training states only.

Within each outer training set, cross-fit an auxiliary evaluator on
three disjoint blocks of series. At a plant score its exact roster,
kits, proximity and resources. For a live preplant at +15s score the
new clock, roster, resources and site pressure. Impute five missing
samples with the training winner. Use terminal labels for no-plant
finishes and replace all or half of other training outcomes by these
soft targets. Fit the same five-second and fifteen-second model as
passagevalue. Compare a direct fit to the same soft labels and audit
hard-label numerical parity. No outer test state enters the teacher.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachgrid16 import grid
from breachvalue16 import changes, verdict
from commitjoint16 import data, fitlog
from history16 import OUT, development, load_forecasts
from passageflow16 import ACCESS
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from scipy.special import expit
from volleyfirst16 import folds


def next_state(d, z, t):
    r = t["r"]
    frame = d.iloc[r]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    k = pd.MultiIndex.from_arrays([rd, sec])
    later = k.get_indexer(pd.MultiIndex.from_arrays([rd, sec + 15]))
    ok = z["cont"] & z["valid"]
    assert (later[ok] >= 0).all()
    state = np.zeros((len(r), 7))
    # Use the final six site and clock features, including the equipment-weighted tilt.
    state[ok, :6] = t["base"][later[ok], -6:]
    state[ok, 6] = np.exp((sec[ok] + 15 - 115) / 30)
    live = z["alive"]
    count = group(live)
    hp = group(z["hp"] * live)
    gear = group(z["gear"] * live)
    x = np.c_[
        count,
        count[:, 0] - count[:, 1],
        count == 1,
        hp,
        hp[:, 0] - hp[:, 1],
        gear,
        gear[:, 0] - gear[:, 1],
        z["kit"].sum(1),
    ]
    return [np.c_[x, state, state[:, 6:] * count], np.c_[x, group(z["near"])]]


def soft(x, y):
    # Penalized logistic regression with C=.04, unpenalized intercept.
    design = np.c_[x, np.ones(len(x))]
    v = np.zeros(design.shape[1])
    ridge = np.eye(len(v)) * 25
    ridge[-1, -1] = 0
    for _ in range(20):
        p = expit(design @ v)
        s = design.T @ (p - y) + ridge @ v
        if np.abs(s).max() < 1e-6:
            break
        v -= np.linalg.solve(design.T @ (design * (p * (1 - p))[:, None]) + ridge, s)
    else:
        raise RuntimeError("soft fit failed")
    return v


def teach(a, fold, x, z, y):
    idx = np.flatnonzero(a)
    label = y.astype(float).copy()
    filled = np.zeros(len(a), int)
    for j in range(3):
        for i, state in enumerate(x):
            use = a & z["valid"] & (z["plant"] == i)
            tr = use & (fold != j)
            te = use & (fold == j)
            assert not (tr & te).any()
            if te.any():
                m = fitlog(state[tr], y[tr], 0.1)
                label[te] = m.predict_proba(state[te])[:, 1]
                filled[te] += 1
    np.testing.assert_array_equal(filled, a & z["valid"])
    assert len(idx) > 0
    return label


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    t = read()
    r = t["r"]
    z = labels()
    g, _ = data()
    b = grid()
    for obj in [z, g, b]:
        np.testing.assert_array_equal(obj["r"], r)
    teachers = next_state(d, z, t)
    fold = pd.factorize(d.series.iloc[r], sort=True)[0] % 3
    impact = changes(g)
    x = t["base"]
    y = t["win"]
    u = np.arange(len(r))
    train = np.c_[x, impact[u, b["code"]], ACCESS[b["state"]], 3 * z["plant"]]
    k = x.shape[1]
    j = k + impact.shape[2]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        ref = load("passagevalue", split, ix)
        p = load("breachgrid", split, ix)["pressure"][:, :, None] * load("breachflow", split, ix)["table"]
        late = load("passageflow", split, ix)["table"]
        pred = dict(state=ref["state"], previous=ref["full"])
        for key in ["distill", "half", "direct", "hard"]:
            pred[key] = np.zeros(len(ix))
        for it, (a, v) in enumerate(groups):
            loc = v[use]
            q = p[loc] * late[loc, :, :, 0]
            h = p[loc] * late[loc, :, :, 1]
            won = (p[loc] * late[loc, :, :, 3]).sum((1, 2))
            tr = a & (z["plant"] | z["cont"])
            target = teach(a, fold, teachers, z, y)
            coeff = soft(x[a], target[a])
            pred["direct"][loc] = expit(x[v] @ coeff[:-1] + coeff[-1])
            for name, goal in [("distill", target), ("half", (target + y) / 2), ("hard", y)]:
                if name == "hard" and it > 1:
                    pred[name][loc] = ref["full"][loc]
                    continue
                beta = soft(train[tr], goal[tr])
                state = x[v] @ beta[:k] + beta[-1]
                value = state[:, None, None] + (impact[v] @ beta[k:j])[:, :, None] + ACCESS @ beta[j:-2]
                pred[name][loc] = won + (q * expit(value) + h * expit(value + 3 * beta[-2])).sum((1, 2))
            if it % 20 == 0:
                print(split, it, flush=True)
        np.testing.assert_allclose(pred.pop("hard"), ref["full"], atol=5e-5)
        np.savez(OUT / f"anchorteach-{split}-local.npz", r=ix, **pred)
        pairs = [
            ("distill", "previous"),
            ("half", "previous"),
            ("direct", "state"),
            ("distill", "direct"),
            ("half", "direct"),
        ]
        rows.extend(score(d.iloc[ix], y[use], pred, pairs, split))
        if split in ("maps", "teams"):
            for row in verdict(dev, split, ix, pred, pairs):
                rows.append(dict(task="all", **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorteach.csv", index=False)
    print(df.query("task=='pre'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
