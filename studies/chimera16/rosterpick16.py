"""Allocate a possible number of losses to exact subsets of five teammates.

Train a conditional logit on all legal victim subsets of the observed
size. The same shared coefficients score the candidate subsets of
every possible size for each held side, with no observation of future
counts. Regularization fixed, no team or map identifiers as predictors.
Only a diagnostic score selects the true count. Compose with held count
probabilities in rosterjoint. The comparison with anchorloss uses
conditional Bernoulli odds on exactly the same alternatives.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from history16 import OUT, development, load_forecasts
from replymix16 import load
from rostergrid16 import CHOICE, CODES, PAIR, K, grid, target
from scipy.special import logit, softmax
from volleyfirst16 import folds


def normalize(score, valid):
    # Normalize each represented count, leave impossible counts at zero.
    q = np.zeros_like(score, dtype=float)
    for k in range(5):
        x = k == K
        allow = valid[:, :, x]
        raw = np.where(allow, score[:, :, x], -1e4)
        q[:, :, x] = softmax(raw, axis=2) * allow
    return q


def odds(p, valid):
    w = logit(p.clip(0.0001, 0.9999)).reshape(len(p), 2, 5)
    return normalize(w @ CHOICE.T, valid)


def fields(g, kind):
    keys = ["base"]
    if kind != "place":
        keys.append("eye")
    if kind not in ["place", "view"]:
        keys.append("lag" if kind == "lag" else "move")
    v = np.concatenate([g[k] for k in keys], axis=3)
    pair = g["pair"] if kind in ["full", "lag"] else g["pair"][:, :, :, :0]
    return v, pair


def training(g, z, u, p):
    code, k = target(z)
    i, s = np.where(z["valid"][:, None] & (k > 0))
    sub = CODES[k[i, s]]
    valid = g["valid"][i[:, None], s[:, None], sub] & (sub >= 0)
    true = code[i, s, None] == sub
    assert (valid.sum(1) > 1).all() and (true.sum(1) == 1).all()
    x = np.concatenate([CHOICE[sub] @ u[i, s], PAIR[sub] @ p[i, s]], axis=2)
    center = x[true]
    # Remove the correct answer's features from every alternative.
    x = (x - center[:, None]) * valid[:, :, None]
    return i, x, valid


def fit(x, valid):
    v = np.zeros(x.shape[2])
    flat = x.reshape(-1, len(v))
    reg = 30 * np.eye(len(v))
    for _ in range(20):
        a = np.where(valid, (flat @ v).reshape(valid.shape), -np.inf)
        p = softmax(a, axis=1)
        avg = (p[:, None, :] @ x)[:, 0]
        grad = avg.sum(0) + reg @ v
        if abs(grad).max() < 2e-5:
            return v
        hess = flat.T @ (flat * p.reshape(-1, 1)) - avg.T @ avg + reg
        step = np.linalg.solve(hess, grad)
        # Guard against overshooting on strongly separated options.
        norm = np.linalg.norm(step)
        v -= step / max(1, norm / 2.5)
    raise RuntimeError("conditional logit failed to converge")


def forecast(g, z, groups, use, kind):
    u, p = fields(g, kind)
    i, x, valid = training(g, z, u, p)
    n = u.shape[3]
    scores = np.zeros((use.sum(), 2, 32))
    for it, (a, b) in enumerate(groups):
        train = a[i]
        beta = fit(x[train], valid[train])
        scores[b[use]] = (u[b] @ beta[:n]) @ CHOICE.T + (p[b] @ beta[n:]) @ PAIR.T
        if it % 20 == 0:
            print(kind, it, flush=True)
    return normalize(scores, g["valid"][use])


def summary(split, g, z, use, bank):
    code, k = target(z)
    rows = []
    for scope, mask in dict(all=k > 0, one=k == 1, multi=k >= 2, plant=z["plant"][:, None] & (k > 0)).items():
        i, s = np.where((z["valid"][:, None] & mask)[use])
        true = code[use][i, s]
        y = np.eye(32)[true]
        for name, p in bank.items():
            v = p[i, s] * (K[None] == K[true, None])
            np.testing.assert_allclose(v.sum(1), 1)
            tie = v == v.max(1, keepdims=True)
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    model=name,
                    n=len(i),
                    brier=((y - v) ** 2).sum(1).mean(),
                    accuracy=((tie * y).sum(1) / tie.sum(1)).mean(),
                    confidence=v.max(1).mean(),
                )
            )
    return rows


def run(kind="full"):
    g = grid()
    z = labels()
    r = z["r"]
    np.testing.assert_array_equal(r, g["r"])
    d = development()[0]
    n = len(load_forecasts()[0])
    rows = []
    tag = "rosterpick" if kind == "full" else "roster" + kind
    for split in ["strict", "maps", "teams", "extra"] if kind == "full" else ["strict"]:
        use, groups = folds(d, r, n, split)
        ix = r[use]
        bank = {kind: forecast(g, z, groups, use, kind)}
        if kind == "full":
            valid = g["valid"][use]
            bank["random"] = normalize(np.zeros(valid.shape), valid)
            p = load("anchorloss", split, ix)["full"]
            bank["live"] = odds(p[:, 0], valid)
            bank["plant"] = odds(p[:, 1], valid)
            tmp = g["peer"][use]
            perm = np.where(g["before"][use] > 0, tmp, np.arange(5))
            mix = (CHOICE[None, None, :, :] * 2 ** perm[:, :, None, :]).sum(3).astype(int)
            other = np.take_along_axis(bank["full"], mix, axis=2)
            bank["wrong"] = other
            for k in range(5):
                np.testing.assert_allclose(other[:, :, k == K].sum(2), bank["full"][:, :, k == K].sum(2))
        rows.extend(summary(split, g, z, use, bank))
        np.savez(OUT / f"{tag}-{split}-local.npz", r=ix, **bank)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{tag}.csv", index=False)
    print(df.query("split=='strict' and scope in ('all','multi')").round(6).to_string(index=False))


if __name__ == "__main__":
    run()
