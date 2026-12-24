"""Fold-local regularized turn probabilities for every off-angle live pair."""

import numpy as np
import torch
from crocoiteeuclaseaixlabel16 import data, read, store, weave
from crocoiteeuclasearlesfit16 import folds
from scipy.special import expit


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def fit(x, y, w, te, predict=None):
    X = gpu(x)
    Y = gpu(y)
    predict = x if predict is None else predict
    assert len(predict) == len(te)
    pred = np.zeros(len(te), "f")
    for start in range(0, len(w), 32):
        m = gpu(w[start : start + 32])
        m = m / m.sum(1, keepdims=True)
        mean = m @ X
        scale = (m @ X.square() - mean.square()).clamp_min(0.0025).sqrt()
        alpha = torch.nn.Parameter(torch.logit((m @ Y).clamp(0.001, 0.999)))
        beta = torch.nn.Parameter(torch.zeros_like(mean))
        opt = torch.optim.AdamW([alpha, beta], lr=0.04, weight_decay=0.01)
        for _ in range(85):
            opt.zero_grad()
            coef = beta / scale
            bias = alpha - (mean * coef).sum(1)
            logits = coef @ X.T + bias[:, None]
            loss = (
                m * torch.nn.functional.binary_cross_entropy_with_logits(logits, Y.expand_as(logits), reduction="none")
            ).sum() + 0.0005 * beta.square().sum()
            loss.backward()
            opt.step()
        rows = np.flatnonzero((te >= start) & (te < start + len(m)))
        with torch.no_grad():
            coef = beta / scale
            bias = alpha - (mean * coef).sum(1)
            local = te[rows] - start
            pred[rows] = expit(bias.cpu().numpy()[local] + (coef.cpu().numpy()[local] * predict[rows]).sum(1))
    assert np.isfinite(pred).all()
    return pred


def run(key, plans, ticks=28):
    b, *_ = data()
    a = read("data", weave)
    label = read("label", store)
    z = read("field", store)
    eligible = label["eligible"]
    i = a["i"][eligible]
    r = a["r"][i]
    y = label["delay"][eligible] <= ticks
    out = {}
    for tag, fields in plans:
        x = np.concatenate([z[name][eligible] for name in fields.split()], 1)
        for k, tr, te in folds(b, a["src"]):
            w = tr[:, i].astype("f") / np.bincount(r)[r].astype("f")
            out[k + tag] = fit(x, y, w, te[i])
        print(tag, flush=True)
    np.savez(store(key), **out)


CORE = "base vision move context"


def models():
    return [
        ("base", "base"),
        ("vision", "base vision"),
        ("move", "base vision move"),
        ("peer", "base vision peer"),
        ("context", CORE),
        ("gun", CORE + " gun"),
        ("step", CORE + " foot"),
        ("both", CORE + " gun foot"),
        ("wrong", CORE + " fakegun fakefoot"),
        ("split", CORE + " older recent foot"),
    ]


if __name__ == "__main__":
    run("fit", models())
