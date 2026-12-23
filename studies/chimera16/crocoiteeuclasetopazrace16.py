"""Specialist first-onset models, without winner or gun-loss gradients."""

import numpy as np
from crocoiteeuclasemicanet16 import data
from crocoiteeuclasetopaznet16 import ANGLE, CUE, OUT, SEEDS, SPLITS, gpu, torch

FILE = OUT / "crocoiteeuclasetopazrace-local.npz"
MODES = ("binary", "split", "factor", "four", "damage", "death", "duel", "both", "weight")


def targets(b, mode):
    active = b["eligible"]
    future = b["actual"]
    first = future & (future.cumsum(-1) == 1)
    late = b["delayed"]
    early = first[..., 0]
    other = active & ~future.any(-1)
    give = b["give"]
    take = b["take"]
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    down = b["lag"][:, :, None]
    lost = b["lag"][:, j]
    danger = other & (down <= 32)
    out = other & (lost <= 32) & (lost < down)
    danger &= ~out
    hit = other & (np.minimum(give, take) <= 32)
    if mode == "binary":
        v = late[..., None]
    elif mode == "four":
        v = first
    elif mode == "damage":
        v = np.stack([early, late, hit], -1)
    elif mode == "death":
        v = np.stack([early, late, danger, out], -1)
    elif mode == "duel":
        v = np.stack([early, late, hit & (give <= take), hit & (take < give)], -1)
    elif mode == "both":
        v = np.stack([early, late, danger | out, hit & ~(danger | out)], -1)
    else:
        v = np.stack([early, late], -1)
    assert not v[~active].any() and v.sum(-1).max() == 1
    return v.astype("f")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    live = gpu(b["eligible"])
    y = gpu(targets(b, mode))
    size = y.shape[-1]

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        v = z.reshape(*idx.shape, 10, 5, 4)[..., :size]
        return v.masked_fill(~live[idx].unsqueeze(-1), -50)

    def forecast(v, label=None):
        if mode == "factor":
            gate = v[..., 0] - 4
            q = v[..., 1] + 1
            if label is not None:
                positive = label.sum(-1)
                return (
                    torch.nn.functional.softplus(gate)
                    - positive * gate
                    + positive * torch.nn.functional.softplus(q)
                    - label[..., 1] * q
                ).sum()
            return gate.sigmoid() * q.sigmoid()
        logit = v - (5.4 if mode == "four" else 4.5)
        allscores = torch.cat([logit, torch.zeros_like(logit[..., :1])], -1)
        if label is not None:
            loss = allscores.logsumexp(-1) - (logit * label).sum(-1)
            if mode == "weight":
                loss = loss * (1 + label[..., 0])
            return loss.sum()
        p = allscores.softmax(-1)
        if mode == "four":
            return p[..., 1:4].sum(-1)
        return p[..., 0 if mode == "binary" else 1]

    for step, idx in enumerate(draws.unbind(1)):
        loss = forecast(run(idx, params), y[idx]) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = forecast(run(gpu(part), avg)).cpu().numpy()
    out[~b["eligible"]] = 0
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    return out


def inputs():
    b = data()
    with np.load(CUE) as c, np.load(ANGLE) as a:
        b["x"] = np.concatenate([b["x"], c["peak"]], -1)
        b.update(dict(a))
    return b


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], 0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
