"""Marginalize over who returns the opening actor's kill.
Each branch pins the killer's gun-death outcome, then scores every other
actor using learned shifts on the directed rival logits."""

import numpy as np
from crocoiteeuclasegarnetnet16 import DATA, ROOT, SEEDS, SPLITS, gpu, torch

FILE = ROOT / "crocoiteeuclasegarnetchain-local.npz"
MODES = ("plain", "binary", "named", "rotate", "deep", "chain")


def branches(b, mode):
    # Rows are current recipients, columns are their possible shooters.
    p = b["killer"][:, None]
    u = np.arange(10)[None, :]
    v = 5 * (1 - u // 5)[:, :, None] + np.arange(5)
    rivals = 5 * (1 - p // 5) + np.arange(5)
    if mode == "rotate":
        from crocoitecostnet16 import rotate

        ok = np.take_along_axis(b["alive"], rivals, axis=1)
        rivals = np.take_along_axis(rivals, rotate(ok)[:, :5], axis=1)
    # Effect categories for a death in one of the other nine slots.
    team = u // 5 == p // 5
    categories = np.broadcast_to(np.where(team[:, :, None], 1, 2), b["mask"].shape)
    categories = np.where(v == p[:, :, None], 3, categories)
    code = np.repeat(categories[:, None], 5, axis=1)
    if mode not in ("binary", "plain", "deep"):
        code = np.where(u[:, None, :, None] == rivals[:, :, None, None], code + 3, code)
        code = np.where(v[:, None, :, :] == rivals[:, :, None, None], 7, code)
    code = np.where((u == p)[:, None, :, None], 0, code)
    if mode in ("plain", "deep"):
        code *= 0
    return np.pad(code, ((0, 0), (1, 0), (0, 0), (0, 0)))


def fit(b, split, mode, seed, code):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    y = gpu(b["y"].astype("f"))
    alive = gpu(b["mask"])
    p = b["killer"]
    killer = gpu(p)
    death = b["y"][np.arange(len(p)), p]
    target = death.any(1) * (1 + death.argmax(1))
    cond = gpu(code[np.arange(len(p)), target])
    width = x.shape[-1]
    deep = mode in ("deep", "chain")

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(width, 1), new(7, 1)]
    if deep:
        params.extend([new(width, 12, width**-0.5), new(12, 1, 0.05)])
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022 if deep else 0.05, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        raw = inputs @ weights[0]
        if deep:
            hidden = torch.nn.functional.silu(inputs @ weights[2])
            raw = raw + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[3]
        logits = (raw.reshape(*idx.shape, 10, 5) - 3).masked_fill(~alive[idx], -50)
        shift = torch.nn.functional.pad(weights[1].squeeze(2), (1, 0))
        return logits, shift

    for step, idx in enumerate(draws.unbind(1)):
        logits, shift = run(idx, params, True)
        # Fixed one-hot encoding for each directed pair.
        mod = (cond[idx].unsqueeze(-1) == torch.arange(8, device="cuda")).float().reshape(n, -1, 8)
        logits = logits + (mod @ shift.unsqueeze(2)).reshape_as(logits)
        loss = (logits.exp().sum(3).log1p() - (logits * y[idx]).sum(3)).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 6, 11), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    grid = gpu(code)
    for part in np.array_split(ids, 1 + ids.shape[1] // 32, axis=1):
        ix = gpu(part)
        logits, shift = run(ix, avg, False)
        k = killer[ix]
        selected = logits.gather(2, k[:, :, None, None].expand(-1, -1, 1, 5)).squeeze(2)
        prob = torch.nn.functional.pad(selected, (1, 0)).softmax(2)
        mod = shift.gather(1, grid[ix].flatten(1)).reshape(*ix.shape, 6, 10, 5)
        mass = (logits.unsqueeze(2) + mod).exp().sum(4)
        risk = mass / (1 + mass)
        risk = torch.where(
            k[:, :, None, None] == torch.arange(10, device="cuda"),
            (torch.arange(6, device="cuda") > 0).float()[:, None],
            risk,
        )
        out[part] = torch.cat([prob.unsqueeze(3), risk], 3).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a:
        b = dict(a)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            code = branches(b, mode)
            forecasts = np.stack([fit(b, split, mode, seed, code) for seed in SEEDS]).astype(float)
            p = forecasts[:, :, :, :1]
            joint = np.concatenate([p, p * forecasts[:, :, :, 1:]], 3).mean(0)
            out[split + "_" + mode] = joint.astype("f")
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
