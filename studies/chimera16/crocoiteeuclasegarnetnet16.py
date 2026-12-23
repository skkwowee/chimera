"""Matched directed inputs and identical pooling. Compare winner-only
training with gun death supervision or an auxiliary signed margin loss."""

import numpy as np
from crocoiteeuclaseflanknet16 import torch
from crocoiteeuclasegarnetdata16 import FILE as DATA
from crocoiteeuclasegarnetdata16 import ROOT, SIDE

FILE = ROOT / "crocoiteeuclasegarnetnet-local.npz"
SPLITS = ("strict", "teams", "maps")
MODES = ("direct", "death", "joint", "margin", "mlp", "neural", "mix")
SEEDS = (7731, 9731)


def gpu(a):
    return torch.as_tensor(a, device="cuda")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    y = gpu(b["y"].astype("f"))
    alive = gpu(b["mask"])
    sign = gpu(SIDE.astype("f"))
    win = gpu(b["win"].astype("f"))
    base = gpu(b[split + "_offset"].astype("f"))
    row = gpu(np.arange(n))[:, None]
    width = x.shape[-1]
    deep = mode in ("mlp", "neural", "mix")

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(width, 1)]
    if deep:
        params.extend([new(width, 12, width**-0.5), new(12, 1, 0.05)])
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022 if deep else 0.05, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        raw = inputs @ weights[0]
        if deep:
            hidden = torch.nn.functional.silu(inputs @ weights[1])
            raw = raw + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[2]
        score = (raw.reshape(*idx.shape, 10, 5) - 3).masked_fill(~alive[idx], -50)
        mass = score.exp().sum(3)
        risk = mass / (1 + mass)
        return score, mass, risk, base[row, idx] + risk @ sign

    for step, idx in enumerate(draws.unbind(1)):
        score, mass, risk, odds = run(idx, params, True)
        target = y[idx]
        death = (mass.log1p() - (score * target).sum(3)).sum() / 32
        direct = torch.nn.functional.binary_cross_entropy_with_logits(odds, win[idx], reduction="sum") / 32
        if mode in ("direct", "mlp"):
            loss = direct
        elif mode in ("death", "neural"):
            loss = death
        elif mode == "margin":
            loss = death + (((risk - target.sum(3)) @ sign) ** 2).sum() / 32
        else:
            loss = death + 2 * direct
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        _, _, risk, _ = run(gpu(part), avg, False)
        out[part] = risk.cpu().numpy()
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a:
        b = dict(a)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.stack([fit(b, split, mode, seed) for seed in SEEDS])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
