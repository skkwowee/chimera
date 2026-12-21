"""Predict the 11 first-two-kill outcomes in one step with new opportunity features.

Use the same direct head as volleydirect16. Add pair geometry,
predicted sight, elapsed attack timers and prior discharges from
the same pause. No actual next opponent, time or survival as input.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import softmax
from volleyfirst16 import folds
from volleygrid16 import read
from volleyjoint16 import NET, RUNS, encode


def fit(x, y, test):
    n, d = x.shape
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.05)
    z = np.ascontiguousarray((x - mean) / scale, dtype="f")
    h = z.T @ z
    prior = np.log(y.mean(0))
    # Approximately whiten the shared design under a typical class.
    # This is an invertible reparameterization. Keep penalty in original basis.
    T = np.linalg.inv(np.linalg.cholesky(0.055 * h + 120 * np.eye(d))).T
    k = y.shape[1]

    def objective(w):
        w = w.reshape(d + 1, k)
        slope = T @ w[:-1]
        raw = (z @ slope.astype("f")).astype(float) + prior + w[-1] / 16
        raw -= raw.max(1, keepdims=True)
        e = np.exp(raw)
        total = e.sum(1)
        loss = np.log(total).sum() - (raw * y).sum() + 60 * (slope**2).sum()
        grad = e / total[:, None] - y
        g = np.vstack([T.T @ (z.T @ grad.astype("f") + 120 * slope), grad.sum(0) / 16])
        return loss / n, g.ravel() / n

    result = minimize(
        objective, np.zeros((d + 1) * k), method="L-BFGS-B", jac=True, options=dict(ftol=2e-8, maxiter=100, gtol=1e-6)
    )
    assert abs(result.jac).max() < 0.00004, (result.message, abs(result.jac).max())
    w = result.x.reshape(d + 1, k)
    return softmax(((test - mean) / scale) @ (T @ w[:-1]) + prior + w[-1] / 16, axis=1)


def design(r):
    def get(name, key="x"):
        with np.load(OUT / f"{name}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], r)
            return z[key]

    x = get("volleydirect-features")
    path = get("triggerpath")
    cue = get("triggercue", "ray")[:, :, 16:]
    team = get("triggerteam")[:, :, :8]
    clock = get("triggergrid", "clock")[:, 59:]
    return np.c_[x, clock, path.max(1), path.sum(1), cue.max(1), cue.sum(1), team.max(1), team.sum(1)].astype(float)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    x = design(r)
    y = encode(t)[0]
    print(x.shape, flush=True)
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        pred = np.zeros_like(y)
        for i, (a, b) in enumerate(groups):
            pred[b] = fit(x[a], y[a], x[b])
            if i % 10 == 0:
                print(split, i, flush=True)
        p = pred[use]
        np.testing.assert_allclose(p.sum(1), 1)
        np.savez(OUT / f"replydirect-{split}-local.npz", r=r[use], direct=p)
        with np.load(OUT / f"volleydirect-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r[use])
            old = f["direct"]
        w = np.ones(use.sum()) / use.sum()
        for key, mat in dict(
            state=np.eye(11), net=NET, sweep=RUNS, two=np.eye(11)[:, 3:].sum(1, keepdims=True)
        ).items():
            before, after = [(((q - y[use]) @ mat) ** 2).sum(1) for q in (old, p)]
            rows.append(
                dict(
                    split=split,
                    task=key,
                    n=len(p),
                    base=w @ before,
                    brier=w @ after,
                    gain=w @ (before - after),
                    **compare(d.iloc[r[use]], before - after, w),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replydirect.csv", index=False)
    print(df.iloc[:4, :6].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
