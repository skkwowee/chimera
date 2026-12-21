"""Refit the direction of a gun kill holding onset and pair probabilities fixed.

Clock is remaining attack timers and recent firing. The full model
adds aim stability over four ticks, recoil and accuracy proxies.
Wrong rotates this added block among live teammates, leaving both
third-party pressure and projected preaim in their correct places.
All model selection and scoring here is exploratory development only.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from edgejoint16 import reduce
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from reticleboard16 import load
from reticleevent16 import data
from scipy.special import expit
from volleyfirst16 import folds
from volleygrid16 import read

SUPPORT = ["base", "team", "path"]
EXTRA = ["clock", "spray", "fine", "punch"]


def mat(z, keys):
    return np.concatenate([z[k] for k in keys], axis=2)


def forecast(x, t, groups):
    idx = np.flatnonzero(t["known"])
    y = t["kill"][idx]
    seen = x[idx, t["pair"][idx]].astype(float)
    p = np.zeros(x.shape[:2])
    for a, b in groups:
        tr = a[idx]
        m = fitlog(seen[tr], y[tr], 0.15)
        p[b] = expit(x[b] @ m.coef_[0] + m.intercept_[0])
    return p


def joint(p, direction):
    a, b = sides(p[:, :50])
    h = a + b
    order = np.arange(25).reshape(5, 5).T.ravel()
    result = np.c_[h * direction, (h * (1 - direction))[:, order], p[:, 50]]
    np.testing.assert_allclose(result.sum(1), 1)
    return result


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = load()
    t = data()
    grid = read()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    np.testing.assert_array_equal(r, grid["r"])
    truth = np.c_[grid["edge"], grid["k"] < 0]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        with np.load(OUT / f"volleyfirst-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r[use])
            old = f["full"]
        a, b = sides(old[:, :50])
        prob = dict(base=a / (a + b).clip(min=1e-90))
        forms = dict(full=SUPPORT + EXTRA, support=SUPPORT, clock=SUPPORT + ["clock"])
        if split == "strict":
            forms["wrong"] = SUPPORT + EXTRA
        for key, keys in forms.items():
            x = mat(z, keys)
            if key == "wrong":
                start = sum(z[k].shape[2] for k in SUPPORT)
                x[:, :, start:] = x[np.arange(len(r))[:, None], z["peer"], start:]
            prob[key] = forecast(x, t, groups)[use]
            del x
            print(split, key, flush=True)
        bank = {k: joint(old, v) for k, v in prob.items()}
        np.testing.assert_allclose(bank["base"], old, atol=1e-11)
        np.savez(OUT / f"reticledir-{split}-local.npz", r=r[use], **bank)
        for task in ["direction", "side", "edge", "victim"]:
            selection = t["known"][use] if task == "direction" else np.ones(use.sum(), bool)
            ids = np.flatnonzero(use)[selection]
            w = np.ones(len(ids)) / len(ids)
            frame = d.iloc[r[ids]]
            err = {}
            for key, q in bank.items():
                if task == "direction":
                    err[key] = (prob[key][selection, t["pair"][ids]] - t["kill"][ids]) ** 2
                else:
                    err[key] = ((reduce(q, task) - reduce(truth[ids], task)) ** 2).sum(1)
            pairs = [("full", k) for k in bank if k != "full"] + [("support", "base"), ("clock", "support")]
            for k, ref in pairs:
                old_loss, new = err[ref], err[k]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=k,
                        ref=ref,
                        n=len(ids),
                        base=w @ old_loss,
                        brier=w @ new,
                        gain=w @ (old_loss - new),
                        **compare(frame, old_loss - new, w),
                    )
                )
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "reticledir.csv", index=False)
    print(df.query("split=='strict' and task in ['direction','side']").iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
