"""Share a hidden layer with a first-hit clock. Only gun death rates
enter the live roster integrator. All auxiliary events are training labels."""

import numpy as np
from crocoiteeuclasehelixlaw16 import compile_process, predict
from crocoiteeuclasehelixnet16 import exposure
from crocoiteeuclaseindigonet16 import DATA, OUT, RAY, SEEDS, SPLITS, design, gpu, torch

FILE = OUT / "crocoiteeuclasejasperaux-local.npz"
MODES = ("direct", "hit", "prior", "either", "coupled", "ratio")


def labels(b, mode):
    length, y = exposure(b, 4, "clock")
    delay = b["give"]
    if mode == "either":
        delay = np.minimum(delay, b["take"])
    first = delay[..., None] - 32 * np.arange(4)
    contact = (first > 0) & (first <= 32) & (first <= length * 32) & b["mask"][..., None]
    if mode == "prior":
        j = 5 * (1 - np.arange(10)[:, None] // 5) + np.arange(5)
        contact &= (delay < np.minimum(b["lag"][:, :, None], b["lag"][:, j]))[..., None]
    risk = np.minimum(length, first.clip(0, 32) / 32)
    assert (contact <= (risk > 0)).all()
    return [np.concatenate(pair, -1).astype("f") for pair in ((length, risk), (y, contact))]


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = 4
    x = gpu(b["x"])
    length, y = map(gpu, labels(b, mode))
    live = gpu(b["mask"])

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    deep = True
    params = [new(x.shape[-1], 8)]
    if deep:
        params.extend([new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 8, 0.05)])
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022 if deep else 0.05, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        raw = inputs @ weights[0]
        if deep:
            hidden = torch.nn.functional.silu(inputs @ weights[1])
            raw = raw + hidden @ weights[2]
        # Smoothly limit the log intensity at unusually large values.
        kill, hit = raw.chunk(2, -1)
        if mode == "coupled":
            kill = (kill + hit) * 0.70710678
        if mode == "ratio":
            kill = hit + 0.69 - torch.nn.functional.softplus(-kill)
        logits = torch.cat([kill, hit + 0.69], -1).reshape(*idx.shape, 10, 5, 8) - 3 - np.log(bins)
        return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)

    for step, idx in enumerate(draws.unbind(1)):
        lograte = run(idx, params, True)
        a, c = (lograte.exp() * length[idx] - lograte * y[idx]).chunk(2, -1)
        loss = (a.sum() + (0 if mode == "direct" else 0.5) * c.sum()) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, bins), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg, False)[..., :4].exp().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    call = compile_process()
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    out = {}
    for split in SPLITS:
        for mode in MODES:
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
