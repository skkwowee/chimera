"""Marginalize the identity of surviving players before predicting a win.

For a given side, endpoint and count, compare each candidate victim
set with removing the team average. Resources use the pause, so
later damage, pickups or transfers are not assumed observed. Learn
a signed excess cost of the lost health, gear, kit, C4 and proximity
on the training outcomes. Keep the joint casualty counts and assume
the two victim identities independent given counts and endpoint.
Sum all legal combinations exactly. Normalize separately per side.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from anchorvalue16 import LOSS, adjust
from breachvalue16 import verdict
from commitjoint16 import data, fitlog
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from rostergrid16 import CHOICE, K, target
from scipy.special import expit
from volleyfirst16 import folds

LINK = 6 * K[:, None] + K[None, :]


def extras(g):
    live = g["live"]
    kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[g["r"], -1]
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[g["r"], -1]
    ready = (hand[:, :, 0] >= 4) & (hand[:, :, 1] > 0) & (hand[:, :, 2] == 0)
    hp = g["health"]
    gear = g["gear"]
    near = np.exp(-g["route"][:, 0] / 900)
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)
    cost = np.stack([hp, gear, kit, ready, g["carrier"], near, near * hp, near * gear], axis=2)
    v = (cost * sign[None, :, None] * live[:, :, None]).reshape(len(live), 2, 5, -1)
    avg = v.sum(2) / group(live)[:, :, None]
    return (CHOICE @ v) - K[None, None, :, None] * avg[:, :, None]


def conditional(raw):
    sums = (raw @ np.eye(6)[K])[:, :, :, K]
    return raw / sums.clip(min=1e-60)


def value(g, z, x, y, folds_, use):
    n = group(z["before"])
    loss = n - group(z["alive"])
    attr = adjust(n, loss, z["plant"][:, None])
    values = extras(g)
    code, _ = target(z)
    picked = values[np.arange(len(n))[:, None], np.arange(2), code].sum(1)
    common = np.c_[x, attr]
    train = np.c_[common, picked]
    j = x.shape[1]
    k = common.shape[1]
    out = np.zeros((use.sum(), 2, 36))
    offset = np.zeros((use.sum(), 2, 32))
    for it, (a, v) in enumerate(folds_):
        tr = a & z["valid"]
        m = fitlog(train[tr], y[tr])
        beta = m.coef_[0]
        base = x[v] @ beta[:j] + m.intercept_[0]
        design = np.stack([adjust(n[v, None], LOSS[None], key) for key in [0, 1]], axis=1)
        loc = v[use]
        out[loc] = base[:, None, None] + design @ beta[j:k]
        offset[loc] = values[v] @ beta[k:]
        q = np.flatnonzero(z["valid"][v])
        i = np.flatnonzero(v)[q]
        logit = out[loc][q, z["plant"][i].astype(int), 6 * loss[i, 0] + loss[i, 1]] + picked[i] @ beta[k:]
        np.testing.assert_allclose(logit, m.decision_function(train[i]), atol=1e-8)
        if it % 30 == 0:
            print(it, flush=True)
    return out, offset


def integrate(bank, count, baseline, offset, term):
    truth = term[:, 1]
    win = dict(neutral=truth + (expit(baseline) * count).sum((1, 2)))
    pred = {k: conditional(p) for k, p in bank.items()}
    for k in pred:
        win[k] = truth.copy()
    for start in range(0, len(count), 256):
        s = slice(start, start + 256)
        joint = count[s][:, :, LINK]
        t = offset[s, 0]
        ct = offset[s, 1]
        pay = expit(baseline[s][:, :, LINK] + t[:, None, :, None] + ct[:, None, None, :])
        for k, v in pred.items():
            mass = joint * v[s, :, 0, :, None] * v[s, :, 1, None, :]
            np.testing.assert_allclose(mass.sum((2, 3)), count[s].sum(2), atol=1e-7)
            win[k][s] += (mass * pay).sum((1, 2, 3))
    return win


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    g, _ = data()
    z = labels()
    t = read()
    r = t["r"]
    for item in [g, z]:
        np.testing.assert_array_equal(item["r"], r)
    y = t["win"]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, folds_ = folds(d, r, len(dev), split)
        ix = r[use]
        raw = load("rosterjoint", split, ix)
        bank = {k: p for k, p in raw.items() if k != "r"}
        term = load("tandemgrid", split, ix)["term"]
        count = load("tandempace", split, ix)["full"]
        pay = load("anchorvalue", split, ix)["q"]
        orig = load("passagevalue", split, ix)
        baseline, offset = value(g, z, t["base"], y, folds_, use)
        win = integrate(bank, count, baseline, offset, term)
        win.update(state=orig["state"], previous=orig["full"], counts=term[:, 1] + (count * pay).sum((1, 2)))
        win["mix"] = (win["previous"] + win["path"]) * 0.5
        pairs = [("path", k) for k in win if k != "path"] + [("mix", "previous"), ("subset", "uniform")]
        rows.extend(score(d.iloc[ix], y[use], win, pairs, split))
        if split in ("maps", "teams"):
            for rec in verdict(dev, split, ix, win, pairs):
                rows.append(dict(task="benchmark", **rec))
        np.savez(OUT / f"rostervalue-{split}-local.npz", r=ix, baseline=baseline, offset=offset, **win)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rostervalue.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
