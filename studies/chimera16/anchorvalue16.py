"""From preplant to the roster at the plant or the live +15s checkpoint.

Separate probabilities for zero to four losses on each side under
conditional independence. Renormalize to require one survivor per team.
Value gives 0 or 1 for a no-plant round end and learns the other cases
using observed branches and attrition on training rounds. Integrate
the predicted branch and casualty distributions for held pauses.
The immediate plant retake model is separate and trained only within
training plant cases. It never takes the observed plant as input at test.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from breachvalue16 import verdict
from commitjoint16 import data, fitlog
from fuserisk16 import counts
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from passagevalue16 import score
from pressmatch16 import compare
from replymix16 import load
from scipy.special import expit
from volleyfirst16 import folds

LOSS = np.indices((6, 6)).reshape(2, 36).T


def mass(p, number):
    a = counts(p) * (LOSS[None] < number[:, None]).all(2)
    a /= a.sum(1, keepdims=True)
    np.testing.assert_allclose(a.sum(1), 1)
    return a


def adjust(number, loss, plant):
    left = number - loss
    loss = np.broadcast_to(loss, left.shape)
    flag = np.broadcast_to(plant, left.shape[:-1] + (1,))
    return np.concatenate(
        [3 * flag, 3 * loss, loss / number, 2 * (left == 1), flag * left, flag * (left == 1)], axis=-1
    )


def contest(g):
    r = g["r"]
    live = g["live"]
    k = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, -1] * live
    h = group(g["health"] * live)
    v = group(g["gear"] * live)
    a = group(np.exp(-g["route"][:, 0] / 1000) * live)
    n = group(live)
    return np.c_[n, n[:, 0] - n[:, 1], h[:, 0] - h[:, 1], v[:, 0] - v[:, 1], a, k.sum(1), g["clock"] / 100]


def expected(x, z, y, a, b, train, design):
    tr = a & z["valid"]
    m = fitlog(train[tr], y[tr])
    k = x.shape[1]
    v = m.coef_[0]
    base = x[b] @ v[:k] + m.intercept_[0]
    q = expit(base[:, None, None] + design[b] @ v[k:])
    return q


def retake(s, z, y, a, b, attr, design):
    tr = a & z["plant"]
    target = z["wait"] >= 0
    out = []
    for key in ("start", "win"):
        goal = target if key == "start" else 1 - y
        direct = fitlog(s[tr], goal[tr])
        m = fitlog(np.c_[s[tr], attr[tr]], goal[tr])
        w = m.coef_[0]
        fixed = s[b] @ w[: s.shape[1]] + m.intercept_[0]
        full = expit(fixed[:, None] + design[b, 1] @ w[s.shape[1] :])
        out.append((direct.predict_proba(s[b])[:, 1], full))
    return out


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    t = read()
    g, _ = data()
    z = labels()
    r = z["r"]
    np.testing.assert_array_equal(r, g["r"])
    np.testing.assert_array_equal(r, t["r"])
    n = group(z["before"])
    lost = n - group(z["alive"])
    y = t["win"]
    s = contest(g)
    x = t["base"]
    attr = adjust(n, lost, z["plant"][:, None])
    train = np.c_[x, attr]
    design = np.stack([adjust(n[:, None], LOSS[None], k) for k in [0, 1]], axis=1)
    i = np.flatnonzero(z["valid"])
    code = 6 * lost[:, 0] + lost[:, 1]
    np.testing.assert_array_equal(attr[i], design[i, z["plant"][i].astype(int), code[i]])
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        ref = load("passagevalue", split, ix)
        pred = {k: ref[k] for k in ["state", "early", "late"]}
        pred["previous"] = ref["full"]
        p = load("anchorloss", split, ix)
        flow = load("passageflow", split, ix)
        branch = flow["full"]
        bank = {
            k: np.stack([mass(p[k][:, j], n[use]) for j in (0, 1)], axis=1)
            for k in ["roster", "place", "full", "wrong"]
        }
        q = np.zeros_like(bank["full"])
        hold = np.zeros((len(ix), 2, 36))
        direct = np.zeros((len(ix), 2))
        for a, b in groups:
            loc = b[use]
            q[loc] = expected(x, z, y, a, b, train, design)
            for k, (u, v) in enumerate(retake(s, z, y, a, b, attr, design)):
                hold[loc, k] = v
                direct[loc, k] = u
        vals = {k: (q * w).sum(2) for k, w in bank.items()}
        vals["static"] = q[:, :, 0]
        for k, v in vals.items():
            pred[k] = branch[:, 3] + (branch[:, :2] * v).sum(1)
        ret = (hold * bank["full"][:, 1:2]).sum(2)
        pred["retake"] = branch[:, 3] + branch[:, 0] * vals["full"][:, 0] + branch[:, 1] * (1 - ret[:, 1])
        pred["mix"] = 0.5 * (pred["full"] + pred["previous"])
        pred["direct"] = flow["direct"][:, 3] + (flow["direct"][:, :2] * vals["full"]).sum(1)
        plant = z["plant"][use]
        frame = d.iloc[ix]
        for col, task in enumerate(["touch", "ct_win"]):
            target = (z["wait"][use] >= 0) if col == 0 else 1 - y[use]
            for scope, mask in [("conditional", plant), ("joint", ix >= 0)]:
                base, new = direct[:, col], ret[:, col]
                goal = target * plant
                if scope == "joint":
                    base = base * branch[:, 1]
                    new = new * branch[:, 1]
                w = np.ones(mask.sum()) / mask.sum()
                rows.append(
                    dict(
                        task=scope + "_" + task,
                        split=split,
                        model="full",
                        ref="direct",
                        **compare(frame.iloc[mask], goal[mask], base[mask], new[mask], w),
                    )
                )
        pairs = [("full", k) for k in pred if k != "full"] + [("mix", "previous"), ("retake", "previous")]
        rows.extend(score(frame, y[use], pred, pairs, split))
        if split in ("maps", "teams"):
            for row in verdict(dev, split, ix, pred, pairs):
                rows.append(dict(task="all", **row))
        np.savez(OUT / f"anchorvalue-{split}-local.npz", r=ix, q=q, ret=ret, plain=direct, **pred)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorvalue.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
