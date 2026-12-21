"""Which of the 25 possible pairs will give the first firearm hit?

Rank all living T-CT pairs with a shared conditional logit. The training
risk set consists of windows with at least one hit by three seconds.
Forecast all windows. Split ties between the edges on the first tick.
The conditional diagnostic scores only observed hits. edgejoint16
combines the ranking with a separately estimated occurrence probability.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import softmax


def read():
    with np.load(OUT / "edgeboard-local.npz") as f:
        z = dict(f)
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        t = dict(f)
    np.testing.assert_array_equal(z["r"], t["r"])
    return z, t


def sides(x):
    n = len(x)
    return x[:, :25], x[:, 25:].reshape(n, 5, 5, *x.shape[2:]).swapaxes(1, 2).reshape(n, 25, *x.shape[2:])


def pool(z):
    a, b = sides(z["state"])
    c, e = sides(z["cue"])

    def stack(*cols):
        return np.stack(cols, 2).astype("f")

    near = a[:, :, 0]
    face = a[:, :, 2] + b[:, :, 2]
    both = a[:, :, 4]
    sight = a[:, :, 9] + b[:, :, 9]
    base = stack(
        near,
        near**2,
        face,
        both,
        near * face,
        near * both,
        a[:, :, 7] + b[:, :, 7],
        sight,
        a[:, :, 11] + b[:, :, 11],
        a[:, :, 13] + b[:, :, 13],
        a[:, :, 15] + b[:, :, 15],
        a[:, :, 16] + b[:, :, 16],
        a[:, :, 22] + b[:, :, 22],
        c[:, :, 0] + e[:, :, 0],
        c[:, :, 4] + e[:, :, 4],
        c[:, :, 6] + e[:, :, 6],
        c[:, :, 8] + e[:, :, 8],
        c[:, :, 10] + e[:, :, 10],
    )

    def motion(key):
        x, y = sides(z[key])
        first = np.maximum(x[:, :, 0], y[:, :, 0])
        anymove = np.maximum(x[:, :, 1], y[:, :, 1])
        return stack(first, first * face, first * near, anymove, anymove * face)

    def line(key):
        l, r = sides(z[key])
        v = l[:, :, 0] + r[:, :, 0]
        return stack(v, l[:, :, 2] + r[:, :, 2], v * face, v * near, v * both)

    return dict(
        base=base,
        velocity=motion("forward"),
        back=motion("reverse"),
        **{k: line(k) for k in ("side", "axial", "lag", "wrong")},
    )


def fit(x, v, y):
    # Analytic gradient for conditional logit with L2 shrinkage.
    n, m, f = x.shape
    flat = x.reshape(n * m, f)
    observed = y.reshape(-1).astype("f") @ flat
    valid = v.astype(bool)
    assert valid.any(1).all() and not (y[~valid] > 0).any()

    def objective(beta):
        logits = (flat @ beta.astype("f")).astype(float).reshape(n, m)
        logits[~valid] = -np.inf
        top = logits.max(1)
        p = np.exp(logits - top[:, None])
        norm = p.sum(1)
        penalty = 2
        value = (np.log(norm) + top).sum() - observed @ beta + 0.5 * penalty * (beta @ beta)
        grad = (p / norm[:, None]).reshape(-1).astype("f") @ flat - observed + penalty * beta
        return value / n, grad / n

    res = minimize(objective, np.zeros(f), method="L-BFGS-B", jac=True, options=dict(maxiter=95, gtol=2e-5, ftol=5e-9))
    assert abs(res.jac).max() < 0.00045, (res.message, res.jac)
    return res.x


def predict(d, n, z, t):
    r = z["r"]
    valid, reverse = sides(z["valid"])
    np.testing.assert_array_equal(valid, reverse)
    y = sum(sides(t["y"]))
    use = y.sum(1) > 0
    desc = pool(z)
    base = ["base", "velocity"]
    models = dict(
        base=["base"],
        velocity=base,
        side=base + ["side"],
        wrong=base + ["wrong"],
        axial=base + ["axial"],
        lag=base + ["lag"],
    )
    folds = list(partners(d, r, n, "both", True))
    pred = {}
    for name, keys in models.items():
        x = np.concatenate([desc[k] for k in keys], axis=2)
        q = np.zeros_like(y)
        for a, b in folds:
            tr = use & a
            coef = fit(x[tr], valid[tr], y[tr])
            logits = x[b] @ coef
            q[b] = softmax(np.where(valid[b], logits, -np.inf), axis=1)
        np.testing.assert_allclose(q.sum(1), 1)
        pred[name] = q
        print(name, flush=True)
    np.savez(OUT / "edgepick-local.npz", r=r, **pred)
    return y, pred


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z, t = read()
    r = z["r"]
    y, pred = predict(d, n, z, t)
    use = y.sum(1) > 0
    rows = []
    mask = dict(
        all=use,
        core=use & (r < n),
        extra=use & (r >= n),
        late=use & (t["first"] > 64),
        hidden=use & ~z["state"][:, :, 13].any(1),
    )
    for scope, m in mask.items():
        f = d.iloc[r[m]]
        w = np.ones(len(f)) / len(f)
        truth = y[m]
        for model, ref in [
            ("velocity", "base"),
            ("side", "base"),
            ("side", "velocity"),
            ("side", "wrong"),
            ("side", "axial"),
            ("side", "lag"),
        ]:
            p, q = pred[model][m], pred[ref][m]
            loss = ((truth - p) ** 2).sum(1)
            v = ((truth - q) ** 2).sum(1) - loss
            rows.append(
                dict(
                    scope=scope,
                    model=model,
                    ref=ref,
                    n=len(f),
                    top=truth[np.arange(len(p)), p.argmax(1)].mean(),
                    baseline=truth[np.arange(len(q)), q.argmax(1)].mean(),
                    brier=loss.mean(),
                    gain=v.mean(),
                    **compare(f, v, w),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "edgepick.csv", index=False)


if __name__ == "__main__":
    main()
