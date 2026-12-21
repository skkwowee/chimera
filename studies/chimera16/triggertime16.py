"""Time of the next opposing gun death before five seconds.

Predict interval-specific hazards from a single cutoff. Training for
later intervals includes only clocks with no earlier gun death. At
inference propagate remaining mass through all intervals. Never use
realized survival or future time remaining. A matched single-horizon
logit measures whether splitting time helps at five seconds.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import expit, logit
from triggergrid16 import bins, read_grid
from volleyfirst16 import folds
from volleygrid16 import read


def logistic(x, y, test):
    mean = x.mean(0)
    scale = x.std(0).clip(min=0.04)
    z = np.ascontiguousarray((x - mean) / scale, dtype="f")
    init = logit(y.mean())

    def objective(beta):
        score = (z @ beta[:-1].astype("f")).astype(float) + beta[-1] + init
        p = expit(score)
        loss = np.logaddexp(0, score).sum() - score @ y + 40 * (beta[:-1] @ beta[:-1])
        error = p - y
        grad = np.r_[error.astype("f") @ z + 80 * beta[:-1], error.sum()]
        return loss / len(y), grad / len(y)

    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=100, ftol=5e-10, gtol=6e-6),
    )
    assert abs(result.jac).max() < 0.0004, result.message
    return expit((test - mean) / scale @ result.x[:-1] + result.x[-1] + init)


def hazards(x, y, a, b):
    remain = np.ones(b.sum())
    terms = []
    held = x[b]
    for k in range(4):
        train = a & (y >= k)
        prob = logistic(x[train], (y[train] == k).astype(float), held)
        terms.append(remain * prob)
        remain *= 1 - prob
    return np.column_stack([*terms, remain])


def design(g):
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])

        def project(k):
            x = f[k]
            return np.c_[g["clock"], x.max(1), np.log1p(x.sum(1).clip(0))]

        return dict(basic=g["basic"], clock=g["clock"], full=project("x"), reverse=project("back"))


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    g = read_grid()
    r = t["r"]
    np.testing.assert_array_equal(r, g["r"])
    forms = design(g)
    y = bins(t)
    truth = np.eye(5)[y]
    assert (y == 4).sum() == 18582
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        keys = list(forms) if split == "strict" else ["full"]
        bank = {k: np.zeros_like(truth) for k in keys}
        direct = np.zeros(len(r))
        for it, (a, b) in enumerate(groups):
            for k in keys:
                bank[k][b] = hazards(forms[k], y, a, b)
            direct[b] = logistic(forms["full"][a], (y[a] < 4).astype(float), forms["full"][b])
            if it % 15 == 0:
                print(split, it, flush=True)
        with np.load(OUT / f"reticledir-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            orig = 1 - f["full"][:, 50]
        bank = {k: v[use] for k, v in bank.items()}
        for p in bank.values():
            np.testing.assert_allclose(p.sum(1), 1)
        np.savez(OUT / f"triggertime-{split}-local.npz", r=r[use], direct=direct[use], old=orig, **bank)
        for task, cols in dict(now=[0], first_second=[0, 1], delayed=[2, 3], any=[0, 1, 2, 3], interval=None).items():

            def group(x, cols=cols):
                return x if cols is None else x[:, cols].sum(1, keepdims=True)

            act = group(truth[use])
            q = {k: group(v) for k, v in bank.items()}
            if task == "any":
                q.update(old=orig[:, None], direct=direct[use, None])
            frame = d.iloc[r[use]]
            w = np.ones(len(frame)) / len(frame)
            for ref, p in q.items():
                if ref == "full":
                    continue
                new, old = [((v - act) ** 2).sum(1) for v in [q["full"], p]]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=len(frame),
                        observed=act[:, 0].mean(),
                        predicted=q["full"][:, 0].mean(),
                        base=w @ old,
                        brier=w @ new,
                        gain=w @ (old - new),
                        **compare(frame, old - new, w),
                    )
                )
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "triggertime.csv", index=False)
    print(df.query("task=='any'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
