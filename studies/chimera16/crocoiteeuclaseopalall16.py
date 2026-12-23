"""Order every gun death in the window and learn when the sequence stops.
Risk sets are training labels. At inference the solver sums over all prefixes."""

import numpy as np
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasejaspernet16 import gpu
from crocoiteeuclasemicanet16 import OUT, SEEDS, SIDE, SPLITS, data, torch

FILE = OUT / "crocoiteeuclaseopalall-local.npz"
MODES = ("fixed", "clock", "fast", "swing", "both", "heavy", "unit")


def risk(b):
    i, g, t, _, _ = order(b)
    count = b["y"].sum((1, 2))
    assert (count == (t <= 128).sum(1)).all()
    lag = np.where(b["alive"], b["lag"], 0)
    u = np.arange(50) // 5
    v = (1 - u // 5) * 5 + np.arange(50) % 5
    steps = int(count.max()) + 1
    stamp = np.c_[np.zeros(len(i), int), t[:, : steps - 1]]
    alive = (lag[:, None, :] > stamp[:, :, None]) & (stamp[:, :, None] <= 128)
    mask = alive[:, :, u] & alive[:, :, v]
    tie = ((np.diff(t, axis=1) == 0) & (t[:, :-1] <= 128)).any(1)
    obs = 5 * i[:, :steps] + g[:, :steps] % 5
    q, h = np.where((t[:, :steps] <= 128) & ~tie[:, None])
    assert mask[q, h, obs[q, h]].all()
    return mask, tie


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"].astype("f"))
    live = gpu(b["mask"].reshape(len(x), 50))
    y = gpu(b["y"].reshape(len(x), 50).astype("f"))
    masks, tie = risk(b)
    at = gpu(masks.astype("f"))
    ok = gpu((~tie).astype("f"))
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))
    depth = gpu(np.minimum(np.arange(masks.shape[1]), 3).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05), new(1, 1)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        raw = z.reshape(*idx.shape, 50, 4)[..., 0] - 3
        return raw.clamp(-24, 10).masked_fill(~live[idx], -50)

    def slope(w):
        if mode in ("clock", "both", "heavy"):
            return w[3].clamp(-1, 1)
        return w[3] * 0 + (0.5 if mode == "fast" else 0.0)

    for step, idx in enumerate(draws.unbind(1)):
        r = run(idx, params)
        e = r.exp()
        shift = slope(params) * depth
        denom = ((at[idx] * e.unsqueeze(-2)).sum(-1) * (-shift).exp()).log1p()
        count = y[idx].sum(-1)
        order_cost = (torch.arange(masks.shape[1], device="cuda") < count.unsqueeze(-1)) * shift
        loss = denom.sum(-1) + order_cost.sum(-1) - (y[idx] * r).sum(-1)
        total = e.reshape(*idx.shape, 10, 5).sum(-1)
        death = total / (1 + total)
        sides = death.reshape(*idx.shape, 2, 5).sum(-1)
        swing = sides[..., 1] - sides[..., 0]
        weight = {"swing": 1.0, "both": 1.0, "heavy": 3.0, "unit": 0.35}.get(mode, 0.0)
        loss = ((loss + weight * (swing - margin[idx]) ** 2) * ok[idx]).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 51), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part, :50] = run(gpu(part), avg).exp().cpu().numpy()
        out[part, 50] = slope(avg).flatten().cpu().numpy()[:, None]
    out[:, :50][~b["mask"].reshape(len(x), 50)] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
