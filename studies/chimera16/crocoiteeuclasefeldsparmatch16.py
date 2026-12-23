"""Matched-input direct responder classification and a competing first-kill model."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, fields, inputs, torch
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoiteeuclaseonyxedgenet16 import gpu, graph

FILE = OUT / "crocoiteeuclasefeldsparmatch-local.npz"
MODES = ("direct", "first", "react", "wrong", "move", "old", "steps", "fire", "hurt", "sight")


def fit(b, x, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    killer = b["killer"]
    select = np.arange(10) == killer[:, None]
    mask = b["mask"].copy()
    if mode != "first":
        mask &= select[..., None]
    first, _, _, tie, *_ = graph(b)
    y = gpu((first & mask.reshape(len(mask), -1)).astype("f"))
    live = gpu(mask.reshape(len(x), 50))
    valid = gpu((~tie).astype("f"))
    x = gpu(x.reshape(len(mask), 50, -1))
    width = 50
    if mode != "first":
        rows = gpu(np.arange(len(mask)))
        cols = gpu(killer.astype(np.int64))
        width = 5
        x = x.reshape(len(mask), 10, 5, -1)[rows, cols]
        live = live.reshape(len(mask), 10, 5)[rows, cols]
        y = y.reshape(len(mask), 10, 5)[rows, cols]

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 1), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 1, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 2)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        logits = z.reshape(*idx.shape, width).clamp(-20, 12) - 3
        return logits.masked_fill(~live[idx], -50)

    for step, idx in enumerate(draws.unbind(1)):
        z = run(idx, params)
        loss = (valid[idx] * (z.exp().sum(-1).log1p() - (y[idx] * z).sum(-1))).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(mask), width), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        v = run(gpu(part), avg).exp()
        out[part] = (v / (1 + v.sum(-1, keepdim=True))).cpu().numpy()
    if width == 5:
        out[~mask[np.arange(len(mask)), killer]] = 0
        assert np.isfinite(out).all()
        return out
    out[~mask.reshape(len(mask), 50)] = 0
    assert np.isfinite(out).all()
    return out.reshape(-1, 10, 5)[np.arange(len(mask)), killer]


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    x = np.concatenate([b["x"], fields(b)["self"]], -1)
    out = {}
    with np.load(CUE) as f:
        for mode in MODES:
            xx = np.concatenate([x, f["cover" if mode in ("direct", "first") else mode]], -1)
            for split in SPLITS:
                out[split + "_" + mode] = np.mean([fit(b, xx, split, mode, seed) for seed in SEEDS], axis=0)
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
