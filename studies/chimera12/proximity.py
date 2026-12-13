"""Control for proximity using current player geometry without a learned player encoder."""

import json

import numpy as np
import pandas as pd
from expand import ROOT, pair, split
from model import tensors
from next_balance import DEST, targets
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from score import compare, summarize


def geometry(now):
    live = now[:, :, 5] > 0
    out = []
    for lhs, rhs in [(0, 5), (0, 0), (5, 5)]:
        x, y = now[:, lhs : lhs + 5, :3], now[:, rhs : rhs + 5, :3]
        dist = np.linalg.norm(x[:, :, None] - y[:, None, :], axis=-1) / 1500
        ok = live[:, lhs : lhs + 5, None] & live[:, None, rhs : rhs + 5]
        if lhs == rhs:
            ok &= np.triu(np.ones((5, 5), dtype=bool), k=1)
        count = ok.sum((1, 2))
        nearest = np.where(ok, dist, 6).min((1, 2)).clip(max=3)
        out.extend([nearest, nearest**2, np.log1p(nearest * 10), (dist * ok).sum((1, 2)) / count.clip(min=1)])
        for scale in [0.2, 0.5, 1.0]:
            out.append((np.exp(-dist / scale) * ok).sum((1, 2)))
    return np.column_stack(out)


def fit(x, y, classes):
    label = np.eye(classes)[y]

    def obj(w):
        score = x @ w.reshape(-1, classes)
        cost = (logsumexp(score, axis=1) - (score * label).sum(1)).sum() + 5 * w @ w
        grad = (x.T @ (softmax(score, axis=1) - label)).ravel() + 10 * w
        return cost, grad

    opt = minimize(obj, np.zeros(x.shape[1] * classes), method="L-BFGS-B", jac=True, options={"maxiter": 500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(-1, classes)


def design(d, h):
    state = tensors(d, h, "cpu")[0].numpy()
    state = np.column_stack([np.ones(len(d)), state])
    return {"logistic": state, "proximity": np.column_stack([state, geometry(h[:, -1])])}


def predict(d, features, y, classes):
    preds = {k: np.full((len(d), classes), np.nan) for k in features}
    for fold in range(8):
        tr, te = split(d, fold)
        tr = tr[y[tr] >= 0]
        te = te[y[te] >= 0]
        for name, x in features.items():
            b = fit(x[tr], y[tr], classes)
            preds[name][te] = softmax(x[te] @ b, axis=1)
    return preds


def data():
    folders = [ROOT, ROOT / "extra"]
    d = pd.concat([pd.read_csv(p / "rows.csv") for p in folders], ignore_index=True)
    d["pair"] = d.demo.map(pair)
    h = np.concatenate([np.load(p / "history.npy") for p in folders])
    return d, h


def main():
    d, h = data()
    y = targets(d, h[:, -1, :, 5] > 0)
    ix = np.flatnonzero((d.fold >= 0) & (y >= 0))
    p = {k: v[ix] for k, v in predict(d, design(d, h), y, 3).items()}
    with np.load(DEST / "held.npz") as z:
        np.testing.assert_array_equal(ix, z["idx"])
        np.testing.assert_array_equal(y[ix], z["labels"])
        p.update(state=z["p"][:, 0], static_rel=z["p"][:, 1], relational=z["p"][:, 3])
    out = {}
    for task in ["three_class", "any_change", "direction"]:
        frame = d.iloc[ix].copy()
        for name, prob in p.items():
            if task == "three_class":
                loss = ((prob - np.eye(3)[y[ix]]) ** 2).sum(1)
            elif task == "any_change":
                loss = (prob[:, 1] - (y[ix] == 1)) ** 2
            else:
                loss = (prob[:, 2] / (prob[:, 2] + prob[:, 0]) - (y[ix] == 2)) ** 2
            frame[name] = loss
        if task == "direction":
            frame = frame[y[ix] != 1]
        t = summarize(frame, list(p))
        out[task] = dict(brier=t.mean().to_dict(), vs_proximity=compare(t, "proximity", "relational"))
        print(task, out[task])
    (DEST / "proximity.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
