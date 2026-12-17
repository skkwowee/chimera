"""Forecast opening damage and the first ally reply without observing either at test time."""

import numpy as np
import pandas as pd
from convert16 import I, J, interval, outcomes, score, weights
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from perception16 import channels
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

C = J[:, None] // 5 * 5 + (J[:, None] + np.arange(1, 5)) % 5


def predict(x, mask, beta):
    return softmax(np.pad(np.where(mask, x @ beta, -100), ((0, 0), (0, 1))), axis=1)


def fit(x, mask, y):
    def loss(beta):
        p = predict(x, mask, beta)
        grad = np.einsum("ij,ijk->k", (p - y)[:, :-1], x)
        return -(np.log(p) * y).sum() + beta @ beta, grad + 2 * beta

    result = minimize(loss, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    assert result.success, result.message
    return result.x


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    mass, _ = outcomes(valid, 320)
    r, e = np.where(mass == 1)
    allies = live[:, C]
    i, j, k = I[e], J[e], C[e]
    data = np.load(OUT / "outcomes-local.npz")
    hit = data["damage"]
    t = hit[r[:, None], k, i[:, None]]
    when = data["when"][r[:, None], k]
    t = np.where(allies[r, e] & (t > hit[r, i, j, None]) & ((when == 0) | (when >= t)), t, 999)
    first = t.min(1, keepdims=True)
    reply = (t == first) & (first <= 320)
    label = np.column_stack([reply, first == 999]).astype(float)
    label /= label.sum(1, keepdims=True)
    truth = np.zeros((n, 50, 4))
    keep = r < n
    truth[r[keep], e[keep]] = label[keep, :4]
    assert (truth.sum((1, 2)) > 0).sum() == 683
    x = h[:, -1]
    dist, aim = angles(x)
    past = angles(h[:, -2])[1]
    info = channels(h, True)
    seen = info["unimpaired"]

    def features(row, edge):
        a, b, c = I[edge, None], J[edge, None], C[edge]
        u = row[:, None]
        cols = [np.ones(c.shape)]
        for p, q in ((a, b), (a, c), (b, c)):
            cols.extend([np.exp(-dist[u, p, q] / 1000), aim[u, p, q], aim[u, q, p]])
        for p in (a, b, c):
            cols.extend([x[u, p, 5] / 100, x[u, p, 7] / 5000])
        cols.extend(
            [
                past[u, c, a],
                seen[u, 1, c, a],
                seen[u, 0, c, a],
                seen[u, 1, a, c],
                seen[u, 1, c, b],
                info["flash"][u, 1, c].clip(0, 2),
                info["smoke"][u, 1, c, a],
            ]
        )
        return np.stack(np.broadcast_arrays(*cols), -1)

    train = features(r, e)
    rows = []
    w = weights(dev)
    y = dev.win.to_numpy()
    for split in ("teams", "maps"):
        q = np.load(OUT / f"gazeedge-{split}-local.npz")["focus"][:, :50]
        cond = np.full_like(truth, np.nan)
        value = np.full_like(truth, np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            ok = np.isin(r, tr)
            assert not np.isin(r[ok], te).any()
            beta = fit(train[ok], allies[r[ok], e[ok]], label[ok])
            f, g = np.where(reply & ok[:, None])
            win = d.win.to_numpy()[r[f]] == (k[f, g] < 5)
            model = LogisticRegression(C=0.1, max_iter=250).fit(train[f, g], win, sample_weight=label[f, g])
            u, v = np.where(valid[te])
            u = te[u]
            z = features(u, v)
            cond[te] = 0
            value[te] = 0
            cond[u, v] = predict(z, allies[u, v], beta)[:, :4]
            p = model.predict_proba(z.reshape(-1, z.shape[-1]))[:, 1].reshape(-1, 4)
            value[u, v] = np.where(C[v] < 5, p, 1 - p)
        joint = q[..., None] * cond
        assert np.isfinite(joint).all() and joint.sum((1, 2)).max() <= 1.00001
        equal = joint.sum(2, keepdims=True) * allies[:n] / allies[:n].sum(2, keepdims=True).clip(min=1)
        # Within each victim B, break dependence between A and C while preserving both marginals.
        z = joint.reshape(n, 2, 5, 5, 4)
        product = z.sum(2, keepdims=True) * z.sum(4, keepdims=True) / z.sum((2, 4), keepdims=True).clip(min=1e-30)
        for axis in (2, 4):
            np.testing.assert_allclose(product.sum(axis), z.sum(axis), atol=1e-12)
        old = np.load(OUT / f"order-{split}-local.npz")
        base = old["behavior"]

        def loss(p):
            return ((p - truth) ** 2).sum((1, 2)) + (p.sum((1, 2)) - truth.sum((1, 2))) ** 2

        for name, control in (("equal", equal), ("product", product.reshape(joint.shape))):
            # Remove value components that cancel under the respective marginal constraints.
            delta = joint - control
            if name == "equal":
                centered = value - (value * control).sum(2, keepdims=True) / control.sum(2, keepdims=True).clip(
                    min=1e-30
                )
            else:
                shape = product.shape
                m = product
                v = value.reshape(shape)

                def avg(axis, m=m, v=v):
                    return (v * m).sum(axis, keepdims=True) / m.sum(axis, keepdims=True).clip(min=1e-30)

                centered = (v - avg(2) - avg(4) + avg((2, 4))).reshape(value.shape)
            change = delta * centered
            total = change.sum((1, 2))
            np.testing.assert_allclose(total, (delta * value).sum((1, 2)), atol=1e-12)
            pred = np.clip(base + total, 0, 1)
            players = change.reshape(n, -1) @ np.eye(10)[C.ravel()]
            clipping = pred - base - total
            np.testing.assert_allclose(base + players.sum(1) + clipping, pred, atol=1e-12)
            assert abs(players[~live[:n]]).max() < 1e-12
            np.savez(
                OUT / f"triad-{split}-{name}-local.npz",
                joint=joint,
                change=change,
                players=players,
                clipping=clipping,
                pred=pred,
            )
            for task, a, b in (
                ("reply", loss(control), loss(joint)),
                ("winner", (base - y) ** 2, (pred - y) ** 2),
                ("incumbent", (old["inc"] - y) ** 2, (pred - y) ** 2),
            ):
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=name,
                        reference=w @ a,
                        brier=w @ b,
                        ece=score(pred, y, w)["ece"] if task != "reply" else None,
                        **interval(dev, w, a - b),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(9).to_string(index=False))
    table.to_csv(OUT / "triad.csv", index=False)


if __name__ == "__main__":
    main()
