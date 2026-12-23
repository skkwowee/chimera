"""Train signed exchange penalties alongside the death likelihood but
restore full roster propagation at inference. Compare identical draws."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import compile_process, exposure, gpu, predict
from crocoiteeuclasekyaniteshot16 import DATA, OUT, RAY, SEEDS, SPLITS, design, torch

FILE = OUT / "crocoiteeuclaselapisscale-local.npz"
MODES = ("small", "mid", "one", "two", "four", "individual", "reversed", "total")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0]
        z = z + torch.nn.functional.silu(a @ w[1]) @ w[2]
        logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
        rate = (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)
        death = 1 - (-rate.exp().sum((3, 4))).exp()
        side = death.reshape(*idx.shape, 2, 5).sum(-1)
        if mode == "total":
            return rate, side.sum(-1)
        return rate, side[..., 1] - side[..., 0]

    for step, idx in enumerate(draws.unbind(1)):
        rate, s = run(idx, params)
        m = margin[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        if mode == "individual":
            probability = 1 - (-rate.exp().sum((3, 4))).exp()
            direction = ((probability - y[idx].sum((3, 4))) ** 2).sum()
        elif mode == "total":
            direction = ((s - y[idx].sum((2, 3, 4))) ** 2).sum()
        elif mode == "reversed":
            direction = ((s + m) ** 2).sum()
        else:
            direction = ((s - m) ** 2).sum()
        weight = {"small": 0.1, "mid": 0.35, "two": 2.0, "four": 4.0}.get(mode, 1.0)
        loss = (weight * direction + hazard) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 4), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg)[0].exp().detach().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    call = compile_process()
    out = {}
    for split in SPLITS:
        for mode in MODES:
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
