"""Competing first helpers and pre/post death marks given incoming contact.
All candidates share parameters, with one outside option for no support."""

import numpy as np
from crocoiteeuclaseiolitecue16 import FILE as CUE
from crocoiteeuclaseiolitecue16 import MODES, OUT
from crocoiteeuclasequartzpath16 import SEEDS, SPLITS, gpu, inputs, torch

FILE = OUT / "crocoiteeuclaseioliterace-local.npz"
__all__ = ["CUE", "FILE", "MODES", "OUT", "SPLITS"]


def dataset():
    b = inputs()
    with np.load(CUE) as f:
        c = dict(f)
    r = c["row"]
    c["base"] = b["x"][r, c["focal"], c["slot"]]
    for split in SPLITS:
        for tag in ("_tr", "_te"):
            c[split + tag] = b[split + tag][:, r]
        assert (c[split + "_te"].sum(0) == 1).all()
    return c


def fit(c, split, mode, seed, objective="race", steps=220):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = c[split + "_tr"], c[split + "_te"]
    if objective == "late":
        tr = tr & c["late"][None, :]
    n = len(tr)
    x = gpu(c["x_" + mode])
    base = gpu(c["base"])
    live = gpu(c["live"])
    winner = gpu(c["winner"].astype("f"))
    y = gpu(np.stack([c["before"], c["after"]], 1).astype("f"))
    tie = gpu(c["tie"].astype("f"))

    def new(k, h, scale=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * scale)

    params = [
        new(base.shape[-1], 2),
        new(x.shape[-1], 2),
        new(base.shape[-1], 12, 0.09),
        new(x.shape[-1], 12, 0.18),
        new(12, 2, 0.05),
    ]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.014, weight_decay=0.2, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (steps, 48)) for t in tr]))

    def run(idx, w):
        a = base[idx]
        v = x[idx].flatten(1, 2)
        shape = (*idx.shape, 4)
        h = (v @ w[3]).reshape(*shape, 12) + (a @ w[2]).unsqueeze(2)
        score = (v @ w[1] + torch.nn.functional.silu(h.flatten(1, 2)) @ w[4]).reshape(*shape, 2)
        z = score + (a @ w[0]).unsqueeze(2) - 3.6
        return z.masked_fill(~live[idx].unsqueeze(-1), -50)

    def forecast(z, idx=None):
        normal = z.exp().sum((2, 3)).log1p()
        if idx is None:
            return (z - normal[..., None, None]).exp()
        chosen = (winner[idx].unsqueeze(-1) * z).sum(2)
        # On a same-tick death only the helper identity is known.
        return (normal - (chosen * y[idx]).sum(2) - tie[idx] * chosen.logsumexp(2)).sum()

    for step, idx in enumerate(draws.unbind(1)):
        loss = forecast(run(idx, params), idx) / 48
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= steps // 2:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / (steps - steps // 2)
    out = np.zeros((len(x), 4, 2), "f")
    size = te.sum(1).max()
    ids = np.stack([np.resize(np.flatnonzero(k), size) if k.any() else np.zeros(size, int) for k in te])
    for part in np.array_split(ids, 1 + size // 96, axis=1):
        p = forecast(run(gpu(part), avg)).cpu().numpy()
        keep = te[np.arange(n)[:, None], part]
        out[part[keep]] = p[keep]
    out[~c["live"]] = 0
    assert np.isfinite(out).all() and out.sum((1, 2)).max() < 1.000001
    return out


def main():
    torch.use_deterministic_algorithms(True)
    c = dataset()
    out = {}
    for mode in MODES:
        for split in SPLITS:
            out[split + "_" + mode] = np.mean([fit(c, split, mode, seed) for seed in SEEDS], 0)
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
