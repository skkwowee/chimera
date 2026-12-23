"""Probability of continuing at least halfway to a constant velocity endpoint."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import rotate
from crocoiteeuclaseonyxedgenet16 import SEEDS, SPLITS, gpu, torch
from crocoiteeuclasezinciteaction16 import FILE as DATA
from crocoiteeuclasezinciteaction16 import OUT, load

FILE = OUT / "crocoiteeuclasezincitemotion-local.npz"
MODES = ("kinetic", "geometry", "reaction", "old", "wrong", "steps", "fire", "damage")


def fit(b, d, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    env = d["geometry"].copy()
    cues = d["past" if mode == "old" else "recent"].copy()
    if mode == "kinetic":
        env *= 0
    if mode in ("geometry", "kinetic"):
        cues *= 0
    if mode in ("steps", "fire", "damage"):
        col = ["steps", "fire", "damage"].index(mode)
        cues *= np.arange(6) // 2 == col
    if mode == "wrong":
        perm = rotate(b["alive"])
        cues = cues[np.arange(len(perm))[:, None], perm]
    x = gpu(np.concatenate([d["base"], env, cues], -1))
    y = gpu(d["y"].astype("f"))
    valid = gpu(d["valid"].astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 3), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 3, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (240, 48)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 2)
        return (a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]).reshape(*idx.shape, 10, 3)

    for step, idx in enumerate(draws.unbind(1)):
        z = run(idx, params)
        loss = (valid[idx] * (torch.nn.functional.softplus(z) - y[idx] * z)).sum() / 48
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 120:
            for a0, w in zip(avg, params, strict=True):
                a0 += w.detach() / 120
    out = np.zeros(tuple(y.shape), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 128, axis=1):
        out[part] = run(gpu(part), avg).sigmoid().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    b = load()[0]
    with np.load(DATA) as f:
        d = dict(f)
    out = {}
    for mode in MODES:
        for split in SPLITS:
            out[split + "_" + mode] = np.mean([fit(b, d, split, mode, seed) for seed in SEEDS], axis=0)
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
