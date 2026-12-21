"""Forecast the two participants' survival two seconds after first damage.

All conditional fits see only training first hits. A simultaneous first
tick splits a unit observation among its directed pairs. Factor the four
outcomes as recipient death, then shooter death given each possible
recipient status. Marginalize the latent status when scoring. The held
grid covers all 50 directions, including those with no hit. Give those
links their separately predicted first-hit mass in costjoint16.
"""

import costgrid16
import coststate16
import numpy as np
import pandas as pd
from commitstrict16 import compare
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def designs():
    base = ["base", "pair"]
    loaded = base + ["gear"]
    team = loaded + ["allies"]
    return dict(
        state=["base"],
        pair=base,
        gear=loaded,
        peer=base + ["peer"],
        team=team,
        full=team + ["support"],
        wrong=team + ["wrong"],
    )


def train(X, code, w):
    def fit(mat, y):
        m = LogisticRegression(C=0.12, solver="newton-cholesky", max_iter=60, tol=2e-6).fit(mat, y, sample_weight=w)
        assert m.n_iter_.max() < 60
        return m.coef_[0], m.intercept_[0]

    dead = code % 2
    f, b = fit(X, dead)
    q, a = fit(np.c_[X, dead * 3], code // 2)
    return np.stack([f, q[:-1]], axis=1), b, a, 3 * q[-1]


def project(coef, x):
    beta, b, a, k = coef
    val = x @ beta
    p = expit(val[..., 0] + b)
    q = expit(val[..., 1] + a)
    s = expit(val[..., 1] + a + k)
    return np.stack([(1 - p) * (1 - q), p * (1 - s), (1 - p) * q, p * s], axis=-1)


def samples(z, t):
    i, j = np.where(t["mass"] > 0)
    x = {key: z[key][i, j].astype(float) for key in z if key not in ("r", "valid")}
    return i, j, x, t["code"][i, j], t["mass"][i, j]


def fit(z, t, folds, modes):
    i, j, x, code, w = samples(z, t)
    n = len(t["r"])
    out = {k: np.zeros((n, 50, 4), "f") for k in modes}
    used = np.zeros(n, bool)
    for it, (a, b) in enumerate(folds):
        assert not used[b].any()
        used[b] = True
        tr = a[i]
        for name, cols in modes.items():
            coef = train(np.column_stack([x[k][tr] for k in cols]), code[tr], w[tr])
            pred = project(coef, np.concatenate([z[k][b] for k in cols], axis=2))
            out[name][b] = pred
        if it % 25 == 0:
            print(it, flush=True)
    for p in out.values():
        np.testing.assert_allclose(p[used].sum(2), 1, atol=2e-7)
    return used, out


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = coststate16.read()
    t = costgrid16.read()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    used, pred = fit(z, t, partners(d, r, n, "both", True), designs())
    assert used.all()
    np.savez(OUT / "costfate-local.npz", r=r, **pred)
    i, j, x, code, w = samples(z, t)
    truth = np.eye(4)[code]
    loss = {}
    for k, p in pred.items():
        err = p[i, j] - truth
        loss[k] = np.c_[(err * err).sum(1), (err[:, 1] + err[:, 3]) ** 2, (err[:, 2] + err[:, 3]) ** 2, err[:, 1] ** 2]
    contrasts = [
        ("pair", "state"),
        ("gear", "pair"),
        ("gear", "peer"),
        ("team", "gear"),
        ("full", "team"),
        ("full", "wrong"),
        ("full", "state"),
    ]
    rows = []
    scopes = dict(
        all=i >= 0,
        core=r[i] < n,
        extra=r[i] >= n,
        unique=t["unique"][i],
        late=t["time"][i] > 64,
        full_time=t["stop"][i] >= t["time"][i] + 128,
        unseen=(x["pair"][:, 4:6].sum(1) == 0),
    )
    for scope, m in scopes.items():
        frame = d.iloc[r[i[m]]]
        weight = w[m] / w[m].sum()
        for k, ref in contrasts:
            for index, name in enumerate(("joint", "recipient", "shooter", "recipient_only")):
                if name != "joint" and scope != "all":
                    continue
                p, q = loss[k][m, index], loss[ref][m, index]
                v = q - p
                rows.append(
                    dict(
                        scope=scope,
                        task=name,
                        model=k,
                        ref=ref,
                        n=w[m].sum(),
                        base=weight @ q,
                        brier=weight @ p,
                        gain=weight @ v,
                        **compare(frame, v, weight),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "costfate.csv", index=False)
    print(df.query("scope=='all' and task=='joint'").iloc[:, :9].to_string(index=False))


if __name__ == "__main__":
    main()
