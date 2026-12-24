"""Train a fold-specific all-cause death clock from snapshots with equal round weights."""

import numpy as np
import torch
from crocoiteeuclasearlesfit16 import data, folds
from crocoiteeuclaseavignonfield16 import cache, read, weave
from crocoiteeuclasesergegrid16 import heddle
from crocoiteeuclasewanelaw16 import losses


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def targets(a):
    g = read("grid", heddle)
    dt = a["dt"]
    np.testing.assert_array_equal(np.where(g["live"], g["delay"], 9999).min(1), dt)
    obs = losses(g, 128)
    return np.c_[dt <= 128, dt <= 32, dt <= 64, obs > 0, obs.sum(1) >= 2, a["yes"], a["reply"] <= 128, a["win"]]


def fit(x, y, r, tr, te, weights, seed, steps=(30, 60, 100), units=24, penalty=0.003, collect=False):
    torch.manual_seed(seed)
    w = tr / np.bincount(r)[r]
    w = gpu(w / w.sum(1, keepdims=True))
    X = gpu(x)
    Y = gpu(y)
    aux = gpu(weights)
    d = x.shape[1]
    out = {t: np.zeros((len(tr), *y.shape) if collect else y.shape, "f") for t in steps}
    for start in range(0, len(tr), 24):
        m = w[start : start + 24]
        n = len(m)
        mu = m @ X
        sd = (m @ X.square() - mu.square()).clamp_min(0.0025).sqrt()
        clean = ((X - mu[:, None]) / sd[:, None]).clamp(-5, 5)

        def init(dims, scale, n=n):
            return torch.nn.Parameter(torch.randn((1, *dims), device="cuda").repeat(n, 1, 1) * scale)

        layer = init((d, units), 0.5 / np.sqrt(d))
        bias = init((1, units), 0.1)
        last = init((units, y.shape[1]), 0.3 / np.sqrt(units))
        intercept = torch.nn.Parameter(torch.logit((m @ Y).clamp(0.01, 0.99))[:, None])
        opt = torch.optim.AdamW([layer, bias, last, intercept], lr=0.018, weight_decay=0.02)
        idx = np.flatnonzero((te >= start) & (te < start + n))
        for epoch in range(1, max(steps) + 1):
            opt.zero_grad()
            pred = torch.nn.functional.silu(clean @ layer + bias) @ last + intercept
            err = torch.nn.functional.binary_cross_entropy_with_logits(pred, Y.expand_as(pred), reduction="none")
            loss = (err * m[:, :, None] * aux).sum() + penalty * (layer.square().sum() + last.square().sum())
            loss.backward()
            opt.step()
            if epoch in steps:
                with torch.no_grad():
                    if collect:
                        val = torch.nn.functional.silu(clean @ layer + bias) @ last + intercept
                        out[epoch][start : start + n] = val.sigmoid().cpu().numpy()
                        continue
                    val = (
                        torch.nn.functional.silu(
                            clean[te[idx] - start, idx][:, None] @ layer[te[idx] - start] + bias[te[idx] - start]
                        )
                        @ last[te[idx] - start]
                        + intercept[te[idx] - start]
                    )
                    out[epoch][idx] = val[:, 0].sigmoid().cpu().numpy()
    assert all(np.isfinite(p).all() and p.max() <= 1 and p.min() >= 0 for p in out.values())
    return out


BASE = "state current motion access history"
SINGLE = [1, 0, 0, 0, 0, 0, 0, 0, 0]
JOINT = [1, 0.25, 0.25, 0.2, 0.2, 0.2, 0.25, 0.15, 0]


def train(key, plans, seeds, steps):
    b, *_ = data()
    a = read("data", weave)
    y = targets(a)
    z = read("field", cache)
    out = {}
    for tag, fields, aux in plans:
        x = np.concatenate(
            [z[name] if not name.startswith("-") else np.zeros_like(z[name[1:]]) for name in fields.split()], 1
        )
        for k, tr, te in folds(b, a["src"]):
            for seed in seeds:
                for epoch, p in fit(x, y, a["r"], tr, te, aux, seed, steps).items():
                    label = k + tag + str(epoch)
                    out[label] = out.get(label, 0) + p / len(seeds)
        print(tag, flush=True)
    np.savez(cache(key), **out)


if __name__ == "__main__":
    train(
        "net",
        [("single", BASE, SINGLE), ("joint", BASE, JOINT), ("signal", BASE + " signal", JOINT)],
        (781,),
        (30, 60, 100),
    )
