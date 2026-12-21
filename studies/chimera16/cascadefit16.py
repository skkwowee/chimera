"""Account for both sides' losses outside the first pair.

Using one shared logit, estimate the chance of at least one other
teammate lost, given the pair and its two survival states. For scoring
integrate over the predicted pair and fate. Also report a diagnostic
with the identities given and the survival states still forecast.
Any-loss probabilities assume independence between the two extra loss
indicators given the pair, its fate and current board. The marginal
side scores do not need this assumption.
"""

import numpy as np
import pandas as pd
from cascadegrid16 import BACK, load, targets
from commitstrict16 import compare
from costgrid16 import read
from exactbridge16 import partners
from firstrike16 import I
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

MODES = dict(state=["base"], pool=["base", "pool"], full=["base", "pool", "duel"], wrong=["base", "pool", "wrong"])


def offsets(role):
    # 0 shooter team, 1 target team. Fate bits are target then shooter.
    c = np.arange(4)
    r = np.full(4, role)
    return 2 * np.column_stack([r, c % 2, c // 2, r * (c % 2), r * (c // 2), c == 3])


def fit(z, t, folds, modes):
    i, k = np.nonzero(t["mass"])
    fallen = targets(t) > 0
    code = t["code"][i, k]
    offset = np.vstack([offsets(role)[code] for role in (0, 1)])
    w = np.tile(t["mass"][i, k], 2)
    i, k = np.tile(i, 2), np.r_[k, BACK[k]]
    possible = z["possible"]
    ok = possible[i, k]
    y = fallen[i, k]
    assert not y[~ok].any()
    n = len(t["r"])
    seen = np.zeros(n, bool)
    out = {name: np.zeros((n, 50, 4, 2), "f") for name in modes}
    sample = {
        name: np.column_stack([*[z[key][i, k] for key in keys], offset]).astype(float) for name, keys in modes.items()
    }
    for step, (a, b) in enumerate(folds):
        assert not seen[b].any() and not (a & b).any()
        seen[b] = True
        train = a[i] & ok
        for name, keys in modes.items():
            m = LogisticRegression(C=0.14, solver="newton-cholesky", max_iter=60, tol=2e-6).fit(
                sample[name][train], y[train], sample_weight=w[train]
            )
            assert m.n_iter_.max() < 60
            beta = m.coef_[0]
            x = np.concatenate([z[q][b] for q in keys], axis=2)
            common = x @ beta[:-6] + m.intercept_[0]
            for role in (0, 1):
                index = BACK if role else np.arange(50)
                prob = expit(common[:, index, None] + offsets(role) @ beta[-6:])
                out[name][b, :, :, role] = prob * possible[b][:, index, None]
        if step % 25 == 0:
            print(step, seen.sum(), flush=True)
    return seen, out


def reduce(mass, side):
    a, b = side[:, :, :, 0], side[:, :, :, 1]
    st = (I < 5)[None, :, None]

    def marginal(p):
        return (mass * p).sum((1, 2))

    extra = np.c_[marginal(np.where(st, a, b)), marginal(np.where(st, b, a))]
    # A two-player loss per side requires the named player and an ally.
    # Two unnamed allies on the same side alone do not qualify.
    shooter = a * (np.arange(4) // 2)
    target = b * (np.arange(4) % 2)
    double = np.c_[marginal(np.where(st, shooter, target)), marginal(np.where(st, target, shooter))]
    return dict(extra=extra, double=double, any=marginal(a + b - a * b)[:, None])


def labels(t):
    i, k = np.nonzero(t["mass"])
    loss = targets(t) > 0
    side = np.stack([loss, loss[:, BACK]], axis=-1).astype(float)[:, :, None, :]
    truth = reduce(t["mass"][:, :, None] * np.eye(4)[t["code"]], side)
    return truth, loss[i, k], loss[i, BACK[k]]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    z = load()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    folds = list(partners(d, r, n, "both", True))
    seen, pred = fit(z, t, folds, MODES)
    assert seen.all()
    np.savez(OUT / "cascadefit-local.npz", r=r, **pred)
    with np.load(OUT / "costfate-local.npz") as f, np.load(OUT / "edgejoint-local.npz") as e:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(r, e["r"])
        fate = f["full"]
        mass = fate * e["full"][:, :50, None]
    truth, a, b = labels(t)
    i, k = np.nonzero(t["mass"])
    truth["given"] = np.c_[a, b].astype(float)
    results = {}
    for name, side in pred.items():
        results[name] = reduce(mass, side)
        results[name]["given"] = (fate[i, k, :, None] * side[i, k]).sum(1)
    np.savez(
        OUT / "cascadefit-odds-local.npz",
        r=r,
        **{name + "_" + task: v for name, q in results.items() for task, v in q.items() if task != "given"},
    )
    rows = []
    for task, y in truth.items():
        known = task == "given"
        loc = i if known else np.arange(len(r))
        weight = t["mass"][i, k] if known else np.ones(len(r))
        for scope, mask in dict(all=r >= 0, core=r < n, extra=r >= n, unique=t["unique"] | ~t["hit"]).items():
            idx = mask[loc]
            frame = d.iloc[r[loc[idx]]]
            w = weight[idx] / weight[idx].sum()

            def err(name, task=task, idx=idx, y=y):
                return ((results[name][task][idx] - y[idx]) ** 2).mean(1)

            for name, ref in [("full", "state"), ("full", "pool"), ("full", "wrong"), ("pool", "state")]:
                v, u = err(name), err(ref)
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=weight[idx].sum(),
                        observed=w @ y[idx].mean(1),
                        forecast=w @ results[name][task][idx].mean(1),
                        base=w @ u,
                        brier=w @ v,
                        gain=w @ (u - v),
                        **compare(frame, u - v, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cascadefit.csv", index=False)
    print(df.query("scope=='all' and model=='full'").iloc[:, :10].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
