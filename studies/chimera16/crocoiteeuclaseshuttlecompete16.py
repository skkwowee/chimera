"""Joint categorical model of T victory or one of five CT defuse completers."""

import numpy as np
import torch
from crocoiteeuclaseshuttleactor16 import data, folds, gpu, options, read, store, weave
from scipy.special import softmax


def joint(base, x, live, truth, train, penalty=3):
    # Normalize candidate mass by live count so zero actor effects reproduce binary logistic.
    b = gpu(np.c_[np.ones(len(base)), base])
    a = gpu(x)
    valid = gpu(live).bool()
    bias = valid.sum(1).double().log()
    y = gpu(truth)
    m = gpu(train)
    n = m.sum(1, keepdims=True)
    d = b.shape[1]
    scale = (m @ b.square() / n - (m @ b / n).square()).clamp_min(0.0025) * penalty
    scale[:, 0] = 0
    reg = torch.cat([scale, torch.ones((len(train), a.shape[2]), device=b.device, dtype=b.dtype) * 2], 1)
    w = torch.zeros_like(reg)
    flat = a.flatten(0, 1)
    for _ in range(28):
        raw = (w[:, :d] @ b.T - bias)[:, :, None] + (w[:, d:] @ flat.T).reshape(len(m), len(b), 5)
        odds = raw.masked_fill(~valid, -torch.inf).exp()
        p = odds / (1 + odds.sum(2, keepdim=True))
        t = p.sum(2)
        residual = (p - y) * m[:, :, None]
        grad = torch.cat([residual.sum(2) @ b, residual.flatten(1) @ flat], 1) + w * reg
        mean = (p.transpose(0, 1) @ a).transpose(0, 1)
        hbb = b.T @ ((m * t * (1 - t))[:, :, None] * b)
        cross = b.T @ ((m * (1 - t))[:, :, None] * mean)
        second = flat.float().T @ ((p * m[:, :, None]).flatten(1)[:, :, None].float() * flat.float())
        haa = second.double() - mean.transpose(1, 2) @ (mean * m[:, :, None])
        h = torch.cat([torch.cat([hbb, cross], 2), torch.cat([cross.transpose(1, 2), haa], 2)], 1)
        step = torch.linalg.solve(h + torch.diag_embed(reg), grad[:, :, None])[:, :, 0]
        norm = step.abs().amax(1, keepdim=True)
        w -= step / (norm / 3).clamp_min(1)
        if norm.max().item() < 1e-6:
            break
    assert norm.max().item() < 1e-5
    return w.cpu().numpy()


def main():
    b, *_ = data()
    h = read("data", weave)
    s = read("access", store)
    fin = read("finish", store)["fin"]
    ref = read("gate", store)
    base = h["rich"]
    n = int(h["size"])
    r = h["r"]
    live = s["live"]
    truth = fin[:, None] == np.arange(5, 10)
    xs = dict(options(s))
    xs["null"] = np.zeros_like(xs["route"][:, :, :1])
    out = {}
    for tag in ["null", "route", "space", "move", "wrong", "gaze", "sound"]:
        a = xs[tag]
        x = a - (a * live[:, :, None]).sum(1, keepdims=True) / live.sum(1)[:, None, None]
        for k, tr, te in folds(b, h["src"]):
            weights = tr / np.bincount(r)[r]
            weights *= 500 / weights.sum(1, keepdims=True)
            w = np.vstack(
                [joint(base, x, live, truth, part) for part in np.array_split(weights, (len(weights) + 7) // 8)]
            )[te[:n]]
            d = base.shape[1] + 1
            offset = w[:, 0] + (base[:n] * w[:, 1:d]).sum(1) - np.log(live[:n].sum(1))
            logits = offset[:, None] + np.einsum("ijk,ik->ij", x[:n], w[:, d:])
            p = softmax(np.c_[np.where(live[:n], logits, -np.inf), np.zeros(n)], axis=1)
            if tag == "null":
                np.testing.assert_allclose(1 - p[:, 5], ref[k + "routedirect"], atol=1e-6)
            out[k + tag] = p
        print(tag, flush=True)
    np.savez(store("compete"), **out)


if __name__ == "__main__":
    main()
