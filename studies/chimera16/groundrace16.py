"""Jointly forecast who collects C4 or no pickup. Estimate round value by summing over all six outcomes."""

import numpy as np
import pandas as pd
from competition16 import degrees
from groundguard16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def fit(x, live, y, tr, te, coefficients=False):
    train = x[tr].copy()
    train[~live[tr]] = 0
    target = np.eye(6)[y[tr]]

    def prob(beta, z, ok):
        logits = np.where(ok, z @ beta, -1000)
        return softmax(np.c_[logits, np.zeros(len(z))], axis=1)

    def loss(beta):
        p = prob(beta, train, live[tr])
        cost = -np.log((target * p).sum(1).clip(min=1e-30)).sum() + 2 * beta @ beta
        grad = np.einsum("ij,ijk->k", (p - target)[:, :5], train) + 4 * beta
        return cost, grad

    res = minimize(loss, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-9})
    assert res.success, res.message
    return res.x if coefficients else prob(res.x, x[te], live[te])


def build(d, h, z):
    ix = z.row.to_numpy()
    state = design(d, h, z)["watch"]
    g = np.load(OUT / "groundguard-local.npz")
    s = h[ix, -1]
    live = s[:, :, 5] > 0
    peers = peer_index(live)[:, :5]
    row = np.arange(len(ix))[:, None]
    route = g["route"]
    distance = route[:, 1]
    near = np.exp(-distance / 500)
    advance = ((route[:, 0] - distance) / 250).clip(-1, 1)
    sight = g["sight"][:, 1, :, 1]
    delay = (distance / 235 - 0.6 * advance).clip(0, 12)
    drop = z[["x", "y", "z"]].to_numpy()
    direction = drop[:, None, :] - s[:, :, :3]
    angle = np.rad2deg(np.arctan2(direction[:, :, 1], direction[:, :, 0]))
    aim = np.abs((angle - s[:, :, 3] + 180) % 360 - 180)
    speed = np.linalg.norm(s[:, :, :3] - h[ix, -2, :, :3], axis=2) / 125
    # A defender already covering the origin has no travel delay in this heuristic.
    ct = np.where(sight[:, 5:], 0, delay[:, 5:])
    pressure = np.where(live[:, None, 5:], np.tanh((delay[:, :5, None] - ct[:, None]) / 2), -1)
    view = np.load(OUT / "pastview-local.npz")["possible"][ix, -3:, 5:, :5].any(1).transpose(0, 2, 1)
    cross = np.exp(-degrees(s)[:, 5:, :5].transpose(0, 2, 1) / 15)
    path = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[ix, -1, 5:, :5, 3].transpose(0, 2, 1)
    risk = np.exp(-path / 700) * live[:, None, 5:]
    fired = np.load(OUT / "fireclock-local.npz")["counts"][ix].sum(1) > 0
    danger = np.stack(
        [
            pressure.max(2),
            (risk * view).max(2),
            (risk * cross).max(2),
            (risk * fired[:, None, 5:]).max(2),
            (risk * sight[:, None, 5:]).max(2),
        ],
        2,
    )
    personal = np.stack(
        [advance, sight, aim / 180, np.exp(-aim / 15), speed, fired, s[:, :, 5] / 100, s[:, :, 7] / 5000], 2
    )[:, :5]
    shared = np.broadcast_to(state[:, None, :], (len(ix), 5, state.shape[1]))
    fixed = np.dstack(
        [
            np.ones_like(near[:, :5]),
            shared,
            near[:, :5],
            distance[:, :5].clip(0, 3000) / 1000,
            g["line"][:, 1, :5].clip(0, 3000) / 1000,
        ]
    )
    agent = np.dstack([fixed, personal])
    fields = dict(
        route=fixed,
        person=agent,
        peer=np.dstack([fixed, personal[row, peers]]),
        threat=np.dstack([agent, danger]),
        origin=np.dstack(
            [agent, danger, z.death.to_numpy()[:, None, None] * np.dstack([fixed[:, :, -3:], personal, danger])]
        ),
        swap=np.dstack([agent, danger[row, peers]]),
    )
    # Each conditional branch describes the current state under one label, including no pickup.
    changes = np.dstack([np.ones_like(near[:, :5]), personal, danger, near[:, :5]])
    branch = np.concatenate(
        [np.broadcast_to(state[:, None, :], (len(ix), 6, state.shape[1])), np.pad(changes, ((0, 0), (0, 1), (0, 0)))], 2
    )
    return live[:, :5], fields, branch


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    z = pd.read_pickle(OUT / "groundclock-local.pkl")
    ix = z.row.to_numpy()
    y = np.load(OUT / "groundwho-local.npy")
    win = d.win.to_numpy()[ix]
    live, x, branch = build(d, h, z)
    test = ix[ix < len(dev)]
    n = len(test)
    rows = []
    for split in ("teams", "maps"):
        p = {k: np.full((n, 6), np.nan) for k in x}
        value = np.full((n, 6), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(a, b).size
            for key, features in x.items():
                p[key][b] = fit(features, live, y, a, b)
            model = LogisticRegression(C=0.15, max_iter=500).fit(branch[a, y[a]], win[a])
            value[b] = model.predict_proba(branch[b].reshape(-1, branch.shape[2]))[:, 1].reshape(-1, 6)
        for v in p.values():
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-7)
            assert not v[:, :5][~live[:n]].any()
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        np.savez(OUT / f"groundrace-{split}-local.npz", value=value, **p)
        for model, control in [
            ("person", "route"),
            ("person", "peer"),
            ("threat", "person"),
            ("threat", "swap"),
            ("threat", "route"),
            ("origin", "threat"),
        ]:
            for task in ("joint", "any", "identity", "win", "win_identity"):
                u, v = p[control], p[model]
                idx = np.arange(n)
                truth = np.eye(6)[y[:n]]
                if task == "any":
                    u, v, truth = u[:, 5], v[:, 5], truth[:, 5]
                if task == "identity":
                    idx = np.flatnonzero(y[:n] < 5)
                    u, v, truth = [t[idx, :5] / t[idx, :5].sum(1, keepdims=True) for t in (u, v, truth)]
                if task.startswith("win"):
                    if task == "win_identity":
                        u = np.c_[u[:, :5] / u[:, :5].sum(1, keepdims=True) * v[:, :5].sum(1, keepdims=True), v[:, 5]]
                    winc = ref.copy()
                    winc[test] = (winc[test] + 0.5 * ((v - u) * value).sum(1)).clip(0, 1)
                    f = dev
                    u, v, truth = ref, winc, dev.win.to_numpy()
                else:
                    f = dev.iloc[test[idx]]
                w = weights(f)
                a = (u - truth) ** 2
                b = (v - truth) ** 2
                if a.ndim == 2:
                    a, b = a.sum(1), b.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        control=control,
                        n=len(f),
                        baseline=w @ a,
                        brier=w @ b,
                        ece=score(v, truth, w)["ece"] if v.ndim == 1 else None,
                        accuracy=w @ (v.argmax(1) == truth.argmax(1)) if v.ndim == 2 else None,
                        **interval(f, w, a - b),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "groundrace.csv", index=False)


if __name__ == "__main__":
    main()
