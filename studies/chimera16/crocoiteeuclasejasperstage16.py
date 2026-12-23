"""Decompose each directed gun death into instant kill or first wound then finish.
Marginalize wound state inside each pair before competing across the live roster."""

import numpy as np
from crocoiteeuclasehelixlaw16 import compile_process, predict
from crocoiteeuclaseindigonet16 import DATA, OUT, RAY, SEEDS, SPLITS, design, exposure, gpu, torch

FILE = OUT / "crocoiteeuclasejasperstage-local.npz"
MODES = ("base", "staged", "shared", "pooled", "reverse")


def labels(b, mode):
    length, y = exposure(b, 4, "clock")
    delay = b["take" if mode == "reverse" else "give"]
    j = 5 * (1 - np.arange(10)[:, None] // 5) + np.arange(5)
    wound = (delay <= 128) & (delay < np.minimum(b["lag"][:, :, None], b["lag"][:, j])) & b["mask"]
    first = delay[..., None] - 32 * np.arange(4)
    pre = np.where(wound[..., None], first.clip(0, 32) / 32, length)
    w = wound[..., None] & (first > 0) & (first <= 32)
    post = length - pre
    early = y * (~wound[..., None])
    late = y * wound[..., None]
    if mode == "base":
        pre, early, post, late = length, y, length * 0, y * 0
    assert (post >= 0).all() and (early + late == y).all()
    if mode != "base":
        assert (post[late > 0] > 0).all() and (pre[w] > 0).all()
    return [np.concatenate(pair, -1).astype("f") for pair in ((pre, pre, post), (early, w, late))]


def integrate(r):
    a, b, c = np.split(r.astype(float), 3, -1)
    free = np.ones_like(a[..., 0])
    hurt = free * 0
    out = []
    for t in range(4):
        h = a[..., t] + b[..., t]
        g = c[..., t]
        delta = np.abs(h - g)
        kernel = np.exp(-np.minimum(h, g)) * np.divide(
            -np.expm1(-delta), delta, out=np.ones_like(delta), where=delta > 0
        )
        prev = free + hurt
        hurt = hurt * np.exp(-g) + free * b[..., t] * kernel
        free = free * np.exp(-h)
        out.append(np.log(prev / (free + hurt)).clip(min=0))
    return np.stack(out, -1)


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = 12
    x = gpu(b["x"])
    length, y = map(gpu, labels(b, mode))
    live = gpu(b["mask"])

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    deep = True
    params = [new(x.shape[-1], bins)]
    if deep:
        params.extend([new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, bins, 0.05)])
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
        a, w, c = raw.chunk(3, -1)
        if mode == "shared":
            a = (a + w) * 0.70710678
        if mode == "pooled":
            c = c.mean(-1, keepdim=True).expand_as(c)
        logits = torch.cat([a - 3 - np.log(4), w - 3 - np.log(4), c - 1], -1).reshape(*idx.shape, 10, 5, bins)
        return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)

    for step, idx in enumerate(draws.unbind(1)):
        lograte = run(idx, params, True)
        a, w, c = (lograte.exp() * length[idx] - lograte * y[idx]).chunk(3, -1)
        loss = (a.sum() + (0 if mode == "base" else 1) * (w.sum() + c.sum())) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, bins), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg, False).exp().cpu().numpy()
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
            v = v[..., :4] if mode == "base" else integrate(v)
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
