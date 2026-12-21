"""Do nonfatal wounds change checkpoint resources and round odds?

Combine the strict held survivor model with the strict conditional HP
model from rosterhurt. Forecast all living players before the plant.
Aim at HP mass remaining at the checkpoint, counting no mass on a
no-plant finish. Value still uses the winner on terminal branches.
For each unresolved outcome, plug the conditional mean of HP lost by
each survivor into the value logit. This approximation ignores wound
correlations with other survivors and uncertainty around the mean.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from anchorvalue16 import LOSS, adjust
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from rostergrid16 import CHOICE, target
from rostervalue16 import LINK, conditional, extras
from scipy.special import expit
from volleyfirst16 import folds


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    g, _ = data()
    t = read()
    z = labels()
    r = z["r"]
    for obj in [t, g]:
        np.testing.assert_array_equal(r, obj["r"])
    count = load("tandempace", "strict", r)["full"]
    term = load("tandemgrid", "strict", r)["term"]
    raw = load("rosterjoint", "strict", r)["path"]
    ref = load("rostervalue", "strict", r)
    q = conditional(raw)
    names = ["full", "radial_step", "vulnerable"]
    with np.load(OUT / "rosterhurt-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        hurt = {k: f[k][:, :, :, 1].astype(float) / 100 for k in names}
    n = group(z["before"])
    hp = g["health"] * z["before"]
    seq = hp[:, None]
    assert all((v >= 0).all() and (v <= seq + 1e-6).all() for v in hurt.values())
    hurt["none"] = np.zeros_like(hurt["full"])
    part = np.arange(len(n))[:, None, None]
    perm = g["peer"]
    hurt["wrong"] = np.minimum(seq, hurt["full"][part, np.arange(2)[None, :, None], perm[:, None]])
    alive = (raw @ (1 - CHOICE)).reshape(len(n), 2, 10) * z["before"][:, None]
    final = z["hp"] * z["alive"]
    ok = z["valid"] | ~z["cont"]
    pred = {k: (alive * (seq - v)).sum(1) for k, v in hurt.items()}
    rows = []
    for task in ["hp", "team"]:

        def mse(x, task=task):
            delta = (x - final) * 100
            return (group(delta) ** 2).mean(1) if task == "team" else (delta**2).sum(1) / n.sum(1)

        err = {k: mse(v)[ok] for k, v in pred.items()}
        w = n[ok].sum(1).astype(float) if task == "hp" else np.ones(ok.sum())
        w /= w.sum()
        for k in hurt:
            if k == "full":
                continue
            gain = err[k] - err["full"]
            rows.append(
                dict(
                    task=task,
                    split="strict",
                    model="full",
                    ref=k,
                    n=ok.sum(),
                    base=w @ err[k],
                    brier=w @ err["full"],
                    gain=w @ gain,
                    **compare(d.iloc[r[ok]], gain, w),
                )
            )
    x = t["base"]
    loss = n - group(z["alive"])
    attr = adjust(n, loss, z["plant"][:, None])
    features = extras(g)
    code, _ = target(z)
    actual = features[np.arange(len(n))[:, None], np.arange(2), code].sum(1)
    wound = group((hp - final) * z["alive"])
    train = np.c_[x, attr, actual, wound]
    j = x.shape[1]
    k = j + attr.shape[1]
    _, groups = folds(d, r, len(dev), "strict")
    y = t["win"]
    out = np.empty_like(count)
    offs = np.empty((len(n), 2, 32))
    coef = np.empty((len(n), 2))
    for a, v in groups:
        tr = a & z["valid"]
        m = fitlog(train[tr], y[tr])
        beta = m.coef_[0]
        base = x[v] @ beta[:j] + m.intercept_[0]
        design = np.stack([adjust(n[v, None], LOSS[None], b) for b in [0, 1]], axis=1)
        out[v] = base[:, None, None] + design @ beta[j:k]
        offs[v] = features[v] @ beta[k:-2]
        coef[v] = beta[-2:]
    win = {k: term[:, 1].copy() for k in hurt}
    for i in range(0, len(n), 256):
        s = slice(i, i + 256)
        mass = count[s][:, :, LINK] * q[s, :, 0, :, None] * q[s, :, 1, None, :]
        for key, val in hurt.items():
            pain = val[s].reshape(-1, 2, 2, 5) @ (1 - CHOICE.T)
            adjust_by = offs[s, None] + pain * coef[s, None, :, None]
            pay = expit(out[s][:, :, LINK] + adjust_by[:, :, 0, :, None] + adjust_by[:, :, 1, None, :])
            win[key][s] += (mass * pay).sum((1, 2, 3))
    win.update(path=ref["path"], previous=ref["previous"])
    pairs = [("full", k) for k in win if k != "full"]
    rows.extend(score(d.iloc[r], y, win, pairs, "strict"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rosterhealth.csv", index=False)
    print(df.iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
