"""Separate the probability of support, first helper and timing relative
to focal death, given confirmed first incoming contact."""

import numpy as np
from crocoiteeuclaseioliterace16 import OUT, SEEDS, SPLITS, gpu, torch
from crocoiteeuclaseioliterace16 import dataset as original
from crocoiteeuclaseioliteupdate16 import FILE as PRIOR
from crocoiteeuclaseioliteupdate16 import FRESH

FILE = OUT / "crocoiteeuclaseberylgatenet-local.npz"
MODES = ("sum", "max", "mean", "shared", "light", "heavy", "detach", "late", "race")


def dataset():
    c = original()
    with np.load(FRESH) as f:
        c.update(dict(f))
    return c


def fit(c, split, mode, seed, feature="lane", steps=220, nested=False):

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = c[split + "_tr"], c[split + "_te"]
    if mode == "late":
        tr = tr & c["late"][None, :]
    n = len(tr)
    x = gpu(c["x_" + feature])
    base = gpu(c["base"])
    live = gpu(c["live"])
    winner = gpu(c["winner"].astype("f"))
    y = gpu(np.stack([c["before"], c["after"]], 1).astype("f"))

    def new(k, h, scale=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * scale)

    params = [
        new(base.shape[-1], 3),
        new(x.shape[-1], 3),
        new(base.shape[-1], 12, 0.09),
        new(x.shape[-1], 12, 0.18),
        new(12, 3, 0.05),
    ]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.014, weight_decay=0.2, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (steps, 48)) for t in tr]))

    def run(idx, w):
        a = base[idx]
        v = x[idx].flatten(1, 2)
        shape = (*idx.shape, 4)
        h = (v @ w[3]).reshape(*shape, 12) + (a @ w[2]).unsqueeze(2)
        hidden = torch.nn.functional.silu(h.flatten(1, 2))
        score = (v @ w[1] + hidden @ w[4]).reshape(*shape, 3)
        if mode == "detach":
            frozen = (v @ w[1] + hidden.detach() @ w[4]).reshape(*shape, 3)
            score = torch.cat([score[..., :1], frozen[..., 1:]], -1)
        z = score + (a @ w[0]).unsqueeze(2)
        return z.masked_fill(~live[idx].unsqueeze(-1), -50)

    def forecast(z, idx=None):
        occurrence = z[..., 0]
        gate = occurrence.logsumexp(2) - 3
        if mode == "max":
            gate = occurrence.max(2).values - 2
        if mode == "mean":
            gate = gate - (occurrence > -49).sum(2).clamp(min=1).log() + 1
        who = occurrence if mode == "shared" else z[..., 1]
        post = z[..., 2]
        if idx is None:
            candidate = gate.sigmoid().unsqueeze(2) * who.softmax(2)
            return candidate.unsqueeze(-1) * torch.stack([(-post).sigmoid(), post.sigmoid()], -1)
        w = winner[idx]
        any_help = w.sum(2)
        loss = torch.nn.functional.softplus(gate) - any_help * gate
        identity = -(w * who.log_softmax(2)).sum(2)
        chosen = (post * w).sum(2)
        timing = y[idx].sum(2) * torch.nn.functional.softplus(chosen) - y[idx][..., 1] * chosen
        weight = {"light": 0.2, "heavy": 3.0}.get(mode, 1.0)
        return (loss + weight * (identity + timing)).sum()

    for step, idx in enumerate(draws.unbind(1)):
        loss = forecast(run(idx, params), idx) / 48
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= steps // 2:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / (steps - steps // 2)
    out = np.zeros((len(x), 4, 2), "f")
    if nested:
        out = np.zeros((n, len(x), 4, 2), "f")
    size = te.sum(1).max()
    ids = np.stack([np.resize(np.flatnonzero(k), size) if k.any() else np.zeros(size, int) for k in te])
    for part in np.array_split(ids, 1 + size // 96, axis=1):
        p = forecast(run(gpu(part), avg)).cpu().numpy()
        keep = te[np.arange(n)[:, None], part]
        if nested:
            rr, cc = np.where(keep)
            out[rr, part[rr, cc]] = p[rr, cc]
        else:
            out[part[keep]] = p[keep]
    if nested:
        out[:, ~c["live"]] = 0
        return out
    out[~c["live"]] = 0
    assert np.isfinite(out).all() and out.sum((1, 2)).max() < 1.000001
    return out


def main():
    torch.use_deterministic_algorithms(True)
    c = dataset()
    out = {}
    with np.load(PRIOR) as prior:
        for mode in MODES:
            for split in SPLITS:
                out[split + "_" + mode] = (
                    prior[split + "_lane"]
                    if mode == "race"
                    else np.mean([fit(c, split, mode, seed) for seed in SEEDS], 0)
                )
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
