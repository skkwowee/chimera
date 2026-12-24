"""Shared nonlinear scorer applied in both directions. Each fold trains with its own masks and scaling."""

import numpy as np
import torch
from crocoiteeuclaseoxfordpool16 import data, folds, read, store, weave


def cuda(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def weights(r, mask, tr):
    m = []
    for y in mask.T:
        count = np.bincount(r[y], minlength=r.max() + 1)
        w = tr * y / np.maximum(1, count[r])
        m.append(w / w.sum(1, keepdims=True))
    return np.stack(m, axis=2)


def train(x, z, r, tr, te, aux, seed, steps=(20, 50, 100), units=24):
    torch.manual_seed(seed)
    ids = np.flatnonzero(z["mask"][:, :2].any(1))
    w = cuda(weights(r[ids], z["mask"][ids], tr[:, ids]))
    y = cuda(z["target"][ids])
    X = cuda(x)
    n = len(tr)
    d = X.shape[-1]
    a = cuda(aux)
    answers = {t: np.zeros(len(r)) for t in steps}
    for start in range(0, n, 32):
        m = w[start : start + 32]
        size = len(m)
        scale = m[:, :, 0]
        # Shared mean and variance for both player perspectives.
        mu = scale @ X[ids].mean(1)
        std = (scale @ X[ids].square().mean(1) - mu.square()).clamp_min(0.01).sqrt()
        clean = ((X[ids].unsqueeze(0) - mu[:, None, None]) / std[:, None, None]).clamp(-5, 5)
        pair = torch.cat([clean, clean.flip(2)], 3).reshape(size, -1, 2 * d)

        def param(shape, s, size=size):
            return torch.nn.Parameter(torch.randn((1, *shape), device="cuda").repeat(size, 1, 1) * s)

        first = param((2 * d, units), 0.4 / np.sqrt(d))
        bias = param((1, units), 0.1)
        last = param((units, 4), 0.25 / np.sqrt(units))
        null = param((1, 1), 0.01)
        opt = torch.optim.AdamW([first, bias, last, null], lr=0.012, weight_decay=0.03)
        test = np.flatnonzero((te >= start) & (te < start + size))
        local = torch.as_tensor(te[test] - start, device="cuda")
        for epoch in range(1, max(steps) + 1):
            opt.zero_grad()
            hidden = torch.nn.functional.silu(pair @ first + bias)
            side = (hidden @ last).reshape(size, -1, 2, 4)
            pred = torch.cat([side[:, :, 0, :3] - side[:, :, 1, :3], side[:, :, :, 3].mean(2, keepdim=True) + null], 2)
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(pred, y.expand_as(pred), reduction="none") * m * a
            ).sum()
            loss = loss + 0.01 * (first.square().sum() + last.square().sum())
            loss.backward()
            opt.step()
            if epoch in steps:
                with torch.no_grad():
                    for offset in range(0, len(test), 8192):
                        block = slice(offset, offset + 8192)
                        g = local[block]
                        c = ((X[test[block]] - mu[g, None]) / std[g, None]).clamp(-5, 5)
                        u = torch.cat([c, c.flip(1)], 2)
                        h = torch.nn.functional.silu(u @ first[g] + bias[g])
                        pred = ((h[:, 0] - h[:, 1]) * last[g, :, 0]).sum(1)
                        answers[epoch][test[block]] = pred.sigmoid().cpu().numpy()
    assert all(np.isfinite(v).all() and v.min() > 0 for v in answers.values())
    return answers


def run(key, plans, seeds=(781,)):
    b, *_ = data()
    a = read("data", weave)
    z = read("features", store)
    r = a["r"][z["read"]]
    out = {}
    torch.backends.cuda.matmul.allow_tf32 = False
    for tag, fields, aux in plans:
        x = np.concatenate([z[name] for name in fields.split()], 2)
        for k, tr, te in folds(b, a["src"][z["read"]]):
            for seed in seeds:
                ans = train(x, z, r, tr, te, aux, seed)
                for t, q in ans.items():
                    out[k + tag + str(t)] = out.get(k + tag + str(t), 0) + q / len(seeds)
        print(tag, flush=True)
    np.savez(store(key), **out)


DIRECT = [1, 0, 0, 0]
JOINT = [1, 0.5, 0.25, 0.25]
CORE = "state path trajectory injury support"
if __name__ == "__main__":
    run(
        "net",
        [
            ("core", CORE, DIRECT),
            ("joint", CORE, JOINT),
            ("sound", CORE + " sound", JOINT),
            ("swap", CORE + " swap", JOINT),
        ],
    )
