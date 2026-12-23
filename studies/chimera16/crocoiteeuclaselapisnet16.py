"""Predict the sign of a nonzero two-second casualty differential.
Pool edge hazards within each side, using no realized magnitude at inference."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import exposure, gpu
from crocoiteeuclasekyaniteshot16 import DATA, OUT, RAY, SEEDS, SPLITS, design, torch

FILE = OUT / "crocoiteeuclaselapisnet-local.npz"
MODES = ("direct", "linear", "unit", "joint", "light", "event", "actor", "heavy")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))
    earliest = np.where(b["alive"], b["lag"], 129)
    first = gpu(((earliest == earliest.min(1, keepdims=True)) & (earliest <= 128)) @ SIDE.astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0]
        if mode != "linear":
            z = z + torch.nn.functional.silu(a @ w[1]) @ w[2]
        logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
        rate = (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)
        side = rate.reshape(*idx.shape, 2, -1).logsumexp(-1)
        return rate, side[..., 1] - side[..., 0]

    for step, idx in enumerate(draws.unbind(1)):
        rate, s = run(idx, params)
        m = first[idx] if mode == "event" else margin[idx]
        gain = m.sign() if mode == "unit" else m
        direction = (torch.nn.functional.softplus(-gain * s) * (m != 0)).sum()
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        weight = {"direct": 0.0, "linear": 0.0, "unit": 0.0, "event": 0.0, "light": 0.1, "heavy": 4.0}.get(mode, 1.0)
        loss = ((0 if mode == "actor" else 1) * direction + weight * hazard) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros(len(x), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg)[1].detach().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
