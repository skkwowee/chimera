"""A direct eleven-class model with pooled geometry from the same clock.

All regimes refit the regularized softmax on training folds only.
Contrast against summing over the direction and identities of each
kill. Compare marginal team kill difference, sweep and full state.
"""

import numpy as np
import pandas as pd
from cascadepath16 import design as graph
from commitstrict16 import compare
from edgehazard16 import design
from edgepick16 import read as board
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import softmax
from volleyfirst16 import folds
from volleygrid16 import read
from volleyjoint16 import NET, RUNS, encode


def multi(x, y, test):
    mean = x.mean(0)
    std = x.std(0).clip(min=0.05)
    z = np.ascontiguousarray((x - mean) / std, dtype=float)
    n, k = z.shape
    m = y.shape[1]
    reg = 120 / n
    prior = np.log(y.mean(0))

    def objective(params):
        mat = params.reshape(k + 1, m)
        raw = z @ mat[:k] + mat[-1] + prior
        raw -= raw.max(1, keepdims=True)
        ex = np.exp(raw)
        norm = ex.sum(1)
        loss = (np.log(norm).sum() - (y * raw).sum()) / n + 0.5 * reg * (params[:-m] @ params[:-m])
        grad = (ex / norm[:, None] - y) / n
        slope = np.vstack([z.T @ grad + reg * mat[:k], grad.sum(0)])
        return loss, slope.ravel()

    result = minimize(
        objective, np.zeros((k + 1) * m), method="L-BFGS-B", jac=True, options=dict(maxiter=100, ftol=1e-9, gtol=1e-5)
    )
    assert abs(result.jac).max() < 0.00035, result.message
    mat = result.x.reshape(k + 1, m)
    return softmax((test - mean) / std @ mat[:k] + mat[-1] + prior, axis=1)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z, _ = board()
    t = read()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    y = encode(t)[0]
    g = graph(d, h, z)
    x = np.c_[design(d, z)["side"], g["base"], g["live"]]
    np.savez(OUT / "volleydirect-features-local.npz", r=r, x=x)
    rows = []
    for split in ["strict", "teams", "maps", "extra"]:
        use, groups = folds(d, r, n, split)
        out = np.full_like(y, np.nan)
        for step, (a, b) in enumerate(groups):
            out[b] = multi(x[a], y[a], x[b])
            if step % 20 == 0:
                print(split, step, flush=True)
        np.testing.assert_allclose(out[use].sum(1), 1)
        np.savez(OUT / f"volleydirect-{split}-local.npz", r=r[use], direct=out[use])
        with np.load(OUT / f"volleyjoint-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            p = f["full"]
        for task, mat in dict(
            net=NET, sweep=RUNS, state=np.eye(11), two=np.r_[np.zeros(3), np.ones(8)][:, None]
        ).items():
            v, u = [(((q - y[use]) @ mat) ** 2).sum(1) for q in [p, out[use]]]
            frame = d.iloc[r[use]]
            w = np.ones(len(frame)) / len(frame)
            rows.append(
                dict(
                    split=split,
                    task=task,
                    n=len(frame),
                    base=w @ u,
                    brier=w @ v,
                    gain=w @ (u - v),
                    **compare(frame, u - v, w),
                )
            )
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "volleydirect.csv", index=False)
    print(df.iloc[:, :6].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
