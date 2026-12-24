"""Learn per-player alignment probabilities with fixed negative subsampling inside training folds."""

import numpy as np
import torch
from crocoiteeuclaseaixfit16 import data, folds, gpu, read, store, weave


def fit(x, y, w, te, keep, seed=29):
    torch.manual_seed(seed)
    X = gpu(x)
    Y = gpu(y[keep])
    train = X[keep]
    answer = np.zeros_like(y, dtype="f")
    for start in range(0, len(w), 16):
        m = gpu(w[start : start + 16])
        m = m / m.sum(1, keepdims=True)
        mu = m @ train
        std = (m @ train.square() - mu.square()).clamp_min(0.01).sqrt()
        clean = ((train - mu[:, None]) / std[:, None]).clamp(-5, 5)
        n = len(m)

        def param(shape, scale, n=n):
            return torch.nn.Parameter(torch.randn((1, *shape), device="cuda").repeat(n, 1, 1) * scale)

        first = param((X.shape[1], 16), 0.5 / np.sqrt(X.shape[1]))
        bias = param((1, 16), 0.1)
        last = param((16, 2), 0.08)
        intercept = torch.nn.Parameter(torch.logit((m @ Y).clamp(0.001, 0.999))[:, None])
        opt = torch.optim.AdamW([first, bias, last, intercept], lr=0.017, weight_decay=0.02)
        for _ in range(60):
            opt.zero_grad()
            pred = torch.nn.functional.silu(clean @ first + bias) @ last + intercept
            loss = (
                m[:, :, None]
                * torch.nn.functional.binary_cross_entropy_with_logits(pred, Y.expand_as(pred), reduction="none")
            ).sum()
            loss = loss + 0.00045 * (first.square().sum() + last.square().sum())
            loss.backward()
            opt.step()
        rows = np.flatnonzero((te >= start) & (te < start + n))
        with torch.no_grad():
            for j in range(0, len(rows), 8192):
                idx = rows[j : j + 8192]
                local = te[idx] - start
                val = ((X[idx] - mu[local]) / std[local]).clamp(-5, 5)
                logits = (
                    torch.nn.functional.silu(val[:, None] @ first[local] + bias[local]) @ last[local] + intercept[local]
                )
                answer[idx] = logits[:, 0].sigmoid().cpu().numpy()
    assert np.isfinite(answer).all()
    return answer


def main():
    b, *_ = data()
    a = read("data", weave)
    z = read("field", store)
    l = read("label", store)
    ext = read("axis", store)
    take = l["eligible"]
    y = l["delay"][take, None] <= np.array([28, 60])
    i = a["i"][take]
    r = a["r"][i]
    prob = np.where(y[:, 1], 1.0, 0.12)
    keep = np.flatnonzero(np.random.default_rng(711).random(len(r)) < prob)
    print(len(keep), flush=True)
    importance = 1 / (prob[keep] * np.bincount(r)[r[keep]])
    out = {}
    for tag in ["full", "peer", "zero", "swap", "simple", "nohelp"]:
        turn = ext["peer" if tag == "peer" else "move"] * int(tag != "simple")
        cue = ext["fake" if tag == "swap" else "past"] * int(tag != "zero")
        speed = z["peer" if tag == "peer" else "move"]
        context = z["context"] * int(tag != "nohelp")
        x = np.c_[z["base"], z["vision"], speed, context, turn, ext["cover"] * int(tag != "nohelp"), cue][take]
        for k, tr, te in folds(b, a["src"]):
            w = tr[:, i[keep]] * importance
            out[k + tag] = fit(x, y, w, te[i], keep)
        print(tag, flush=True)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
