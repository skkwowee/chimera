"""Competing first shots and whether that shooter also lands first damage within 500 ms."""

import numpy as np
import torch
from fireintent16 import inputs
from history16 import OUT, development, folds, load_forecasts


def targets():
    lag = np.load(OUT / "nextfire-local.npy")
    gun = np.where(lag > 0, lag, 999)
    hit = np.load(OUT / "outcomes-local.npz")["damage"]
    hit = np.where(hit > 0, hit, 999).min(2)

    def first(t):
        best = t.min(1, keepdims=True)
        mask = t == best
        return mask & (best <= 32) & (mask.sum(1, keepdims=True) == 1)

    shot = first(gun)
    landed = first(hit)
    same = shot & landed & (hit >= gun)
    return np.c_[shot & ~same, same, ~shot.any(1)].astype("f"), landed, gun, hit


def train(x, live, y, mask, tr, te):
    z = x[tr]
    ok = live[tr]
    target = y[tr, None, :]
    beta = torch.zeros_like(mask)
    beta[:, 0] = -5
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=80, line_search_fn="strong_wolfe")

    def logits(a, b):
        v = (a @ (beta * mask).T).transpose(1, 2)
        v = v.masked_fill(~b[:, None, :], -100).reshape(len(a), -1, 20)
        return torch.nn.functional.pad(v, (0, 1))

    def closure():
        opt.zero_grad()
        loss = -(logits(z, ok).log_softmax(2) * target).sum() / len(tr) + 0.00005 * beta[:, 1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(x[te], live[te]).softmax(2).cpu().numpy()


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live, x, models, mask = inputs(h)
    y = targets()[0]
    assert (y.sum(1) == 1).all()
    assert not y[:, :20].reshape(-1, 2, 10).sum(1)[~live].any()

    def gpu(a):
        return torch.as_tensor(a, device="cuda")

    a, b, c, m = map(gpu, [x, live, y, mask.repeat(2, axis=0).astype("f")])
    for split in ("teams", "maps"):
        out = np.full((n, len(models), 21), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if len(te):
                out[te] = train(a, b, c, m, tr.copy(), te.copy())
        np.testing.assert_allclose(out.sum(2), 1, atol=1e-6)
        np.savez(OUT / f"openrace-{split}-local.npz", **{k: out[:, i] for i, k in enumerate(models)})
        print(split, flush=True)


if __name__ == "__main__":
    main()
