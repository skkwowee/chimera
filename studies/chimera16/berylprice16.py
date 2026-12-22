"""Beryl. Fix damage and training prices, change only the
second tactical projection. All +64 controls refit on the same
risk set. Check the reconstruction against the saved Direct update.
Compare with the refreshed Pivot on the same pauses. Use the same
pricing as Almandine, applying fold-specific prices to held forecasts. Development only.
"""

import numpy as np
import pandas as pd
from almandinevalue16 import (
    OUT,
    SPLITS,
    dataset,
    design,
    held,
    intercept,
    load,
    pack,
    predictors,
    price,
    projected,
    read,
    targets,
    update,
)
from berylnet16 import MAIN, TEST
from berylnet16 import path as controls
from rubyscore16 import bootstrap, development, first
from scipy.special import expit, logit


def main():
    z, _ = load()
    d = development()[0]
    a = dataset()
    _, ctrl = predictors(a)
    state = np.c_[ctrl, update(z)]
    t = targets(z)
    truth = pack(np.eye(141, dtype="f")[t["code"]][:, :, :140].reshape(len(z["i"]), 10, 2, 70).sum(2), z["i"])
    sign = a["sign"]
    win = z["frame"].win.to_numpy(float)
    won = np.where(sign > 0, win, 1 - win)
    rows = []
    for s in SPLITS:
        i = held(z, s)
        y = win[i]
        r = z["r"][i]
        beta = np.zeros_like(truth[i])
        for tr, te in zip(z["train"][s], z["test"][s], strict=True):
            use = tr & z["active"]
            beta[te[i]] = price(intercept(design(state, use))[use], won[use], truth[use], 0.08)
        with np.load(OUT / f"almandinevalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["idx"], i)
            actual = f["revised"]
            direct = f["direct"]
        pivot = projected(z, s, i, "pivot")[0]
        q = {"old_direct": projected(z, s, i, "direct")[0], "old": pivot}
        for key in MAIN + (TEST if s == "strict" else ()):
            j, p, _ = read(z, s, key, controls)
            np.testing.assert_array_equal(i, j)
            mass = p[:, :, :70] + p[:, :, 70:].reshape(len(i), 10, 3, 71)[:, :, :, :70].sum(2)
            q[key] = pack(mass, z["i"][i])
        probs = {}
        for key, law in q.items():
            delta = 0.75 * sign[i] * ((law - pivot) * beta).sum(1)
            probs[key] = expit(logit(actual) + delta)
        np.testing.assert_allclose(probs["old_direct"], direct, atol=1.0e-7)
        np.testing.assert_allclose(probs["old"], actual, atol=1.0e-7)
        probs["mean"] = (probs["pivot"] + probs["old"]) / 2
        np.savez(OUT / f"berylprice-{s}-local.npz", idx=i, kills=z["kills"][i], **probs)
        for scope, g in dict(all=np.arange(len(i)), first=first(r, z["tick"][i], -i)).items():
            stat = bootstrap(d, r[g])
            for k, p0 in probs.items():
                if k == "pivot":
                    continue
                old = (p0[g] - y[g]) ** 2
                new = (probs["pivot"][g] - y[g]) ** 2
                rows.append(
                    dict(split=s, scope=scope, ref=k, n=len(g), base=old.mean(), score=new.mean(), **stat(old - new))
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "berylprice.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and split=='strict'").to_string(index=False))


if __name__ == "__main__":
    main()
