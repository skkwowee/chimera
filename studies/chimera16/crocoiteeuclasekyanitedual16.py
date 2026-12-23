"""Learn a target's total danger and allocate it among living rivals.
After landmark, deaths remove links without redistributing their mass."""

import numpy as np
from crocoiteeuclasejaspernet16 import exposure, gpu
from crocoiteeuclasekyaniteshot16 import DATA, OUT, RAY, SEEDS, SPLITS, compile_process, design, options, predict, torch

FILE = OUT / "crocoiteeuclasekyanitedual-local.npz"
MODES = ("base", "full", "clock", "selector", "wrong", "target", "step")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = 4
    x = gpu(b["x"])
    alt = gpu(b["alt"])
    length, y = map(gpu, exposure(b, bins, mode))
    live = gpu(b["mask"])

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    def init():
        return [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]

    params = init() + init()
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, weights, training):
        def rate(v, w):
            a = v[idx].flatten(1, 3)
            z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
            logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
            return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)

        total = rate(x, weights[:3]).logsumexp(3, keepdim=True)
        choice = rate(alt, weights[3:]).log_softmax(3)
        return total + choice

    for step, idx in enumerate(draws.unbind(1)):
        lograte = run(idx, params, True)
        loss = (lograte.exp() * length[idx] - lograte * y[idx]).sum() / 32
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
    base = b["x"]
    features = options(b)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            feature = {"base": "zero", "selector": "zero", "full": "shot", "clock": "shot"}.get(mode, mode)
            b["x"] = np.concatenate([base, features[feature]], -1)
            b["alt"] = np.concatenate([base, features["shot" if mode in ("full", "selector") else "zero"]], -1)
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode + "_rate"] = v
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
