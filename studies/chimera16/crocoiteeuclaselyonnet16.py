"""Model both opening directions and conditional firearm returns with a shared hidden layer."""

import numpy as np
import torch
from crocoiteeuclaseoxfordnet16 import CORE
from crocoiteeuclaseoxfordpool16 import data, folds, pairs, read, store, weave


def cuda(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def weights(r, mask, tr):
    m = []
    for y in mask.T:
        count = np.bincount(r[y], minlength=r.max() + 1)
        w = tr * y / np.maximum(1, count[r])
        m.append(w / w.sum(1, keepdims=True))
    return np.stack(m, axis=2)


def train(x, z, r, tr, te, seed, timing, trade, steps=(50,), units=24):
    torch.manual_seed(seed)
    ids = np.flatnonzero(z["mask"][:, :2].any(1))
    w = cuda(weights(r[ids], z["mask"][ids], tr[:, ids]))
    y = cuda(z["target"][ids])
    X = cuda(x)
    n = len(tr)
    d = X.shape[-1]
    a = cuda([1, 0.5, 0.25, 0.25])
    clock = cuda(z["clock"][ids])
    reply = cuda(z["reply"][ids])
    gate = cuda(z["eligible"][ids])
    answers = {t: np.zeros((len(r), 2, 3)) for t in steps}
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
        swing = param((units, 1), 0.01)
        answer = param((units, 1), 0.05)
        intercept = param((1, 1), 0.01)
        opt = torch.optim.AdamW([first, bias, last, null, swing, answer, intercept], lr=0.012, weight_decay=0.03)
        test = np.flatnonzero((te >= start) & (te < start + size))
        local = torch.as_tensor(te[test] - start, device="cuda")
        for epoch in range(1, max(steps) + 1):
            opt.zero_grad()
            hidden = torch.nn.functional.silu(pair @ first + bias)
            side = (hidden @ last).reshape(size, -1, 2, 4)
            pred = torch.cat([side[:, :, 0, :3] - side[:, :, 1, :3], side[:, :, :, 3].mean(2, keepdim=True) + null], 2)
            change = (hidden @ swing).reshape(size, -1, 2)
            pred[:, :, 0] = pred[:, :, 0] + timing * clock * (change[:, :, 0] - change[:, :, 1])
            response = (hidden @ answer).reshape(size, -1, 2) + intercept - 1.4
            observed = torch.where(y[:, 0].bool(), response[:, :, 0], response[:, :, 1])
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(pred, y.expand_as(pred), reduction="none") * m * a
            ).sum()
            loss = (
                loss
                + trade
                * (
                    m[:, :, 0]
                    * gate
                    * torch.nn.functional.binary_cross_entropy_with_logits(
                        observed, reply.expand_as(observed), reduction="none"
                    )
                ).sum()
            )
            loss = loss + 0.01 * (answer.square().sum() + swing.square().sum())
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
                        slope = timing * ((h[:, 0] - h[:, 1]) * swing[g, :, 0]).sum(1)
                        ret = (h @ answer[g]).squeeze(-1) + intercept[g, :, 0] - 1.4
                        for j, sign in enumerate((1, -1)):
                            answers[epoch][test[block], j] = (
                                torch.cat([(pred + sign * slope)[:, None], ret], 1).sigmoid().cpu().numpy()
                            )
    assert all(np.isfinite(v).all() and v.min() > 0 for v in answers.values())
    return answers


def path(k):
    return store(k).with_name("crocoiteeuclaselyon" + k + "-local.npz")


def setup():
    b, *_ = data()
    a = read("data", weave)
    z = read("features", store)
    i = z["read"]
    e, rev, yes, y = pairs(a)
    count = np.bincount(2 * a["i"] + a["u"] // 5, minlength=2 * len(a["r"])).reshape(-1, 2)
    live = np.array(
        [np.bincount(2 * a["i"] + a["u"] // 5, weights=a["u"] == j, minlength=2 * len(a["r"])) for j in range(10)]
    )
    alive = (live > 0).sum(0).reshape(count.shape)
    mask = alive[i[:, None], a["v"][np.stack([e, rev], 1)] // 5] > 1
    z.update(
        clock=np.where(a["dt"][i] <= 32, 1.0, -1.0),
        reply=a["reply"][i] <= 128,
        eligible=mask[np.arange(len(i)), (~y).astype(int)],
    )
    assert not (yes & z["reply"] & ~z["eligible"]).any()
    return b, a, z, mask


def fit(key, plans, extra=None):
    b, a, z, mask = setup()
    if extra is not None:
        z.update(extra)
    r = a["r"][z["read"]]
    out = {}
    for tag, timing, trade, fields in plans:
        x = np.concatenate([z[name] for name in fields.split()], 2)
        for k, tr, te in folds(b, a["src"][z["read"]]):
            p = np.mean([train(x, z, r, tr, te, seed, timing, trade)[50] for seed in (29, 190, 464)], 0)
            p[:, :, 1:] *= mask[:, None, :]
            out[k + tag] = p.astype("f")
        print(tag, flush=True)
    np.savez(path(key), **out)


if __name__ == "__main__":
    fit(
        "net",
        [
            (name, t, w, CORE)
            for name, t, w in [
                ("base", 0, 0),
                ("clock", 0.35, 0),
                ("full", 1, 0),
                ("reply", 0, 0.5),
                ("joint", 0.35, 0.5),
            ]
        ],
    )
