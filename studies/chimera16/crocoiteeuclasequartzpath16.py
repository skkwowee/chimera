"""Learn who responds within a second of first contact. All predictions
condition only on information available at the landmark."""

import numpy as np
from crocoiteeuclasequartzlabel16 import FILE as LABEL
from crocoiteeuclasetopazrace16 import OUT, SEEDS, SPLITS, gpu, inputs, torch

FILE = OUT / "crocoiteeuclasequartzpath-local.npz"
MODES = ("direct", "factor", "pool", "chain", "light", "heavy", "separate")
NAMES = ("window", "reply", "help", "direct", "shooter", "traded")


def dataset():
    b = inputs()
    with np.load(LABEL) as f:
        b["outcome"] = np.stack([f[k] for k in ("early", "late", *NAMES)], -1).astype("f")
    return b


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    live = gpu(b["eligible"])
    y = gpu(b["outcome"])
    size = y.shape[-1]

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 8), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 8, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        h = torch.nn.functional.silu(a @ w[1])
        z = a @ w[0] + h @ w[2]
        if mode == "separate":
            z = torch.cat([z[..., :2], a @ w[0][..., 2:] + h.detach() @ w[2][..., 2:]], -1)
        v = z.reshape(*idx.shape, 10, 5, 8)[..., :size]
        return v.masked_fill(~live[idx].unsqueeze(-1), -50)

    offset = gpu(np.array([-4, 1, 0.7, -1, -2, 0.4, -1.5, -3], "f"))
    bias = gpu(np.array([-4, -4.5, -5, -6, -6.5, -5, -6, -8], "f"))

    def forecast(v, label=None):
        direct = mode == "direct"
        z = v + (bias if direct else offset)
        if label is not None:
            early, late = label[..., 0:1], label[..., 1:2]
            hit = early + late
            follow = label[..., 2:]
            if direct:
                y = torch.cat([early, late, late * follow], -1)
                return (torch.nn.functional.softplus(z) - y * z).sum()
            timing = (
                torch.nn.functional.softplus(z[..., 0:1])
                - hit * z[..., 0:1]
                + hit * torch.nn.functional.softplus(z[..., 1:2])
                - late * z[..., 1:2]
            )
            at = hit if mode == "pool" else late
            loss = (torch.nn.functional.softplus(z[..., 2:]) - follow * z[..., 2:]) * at
            if mode == "chain":
                loss = torch.cat([loss[..., :-1], loss[..., -1:] * follow[..., 3:4]], -1)
            w = {"light": 0.1, "heavy": 2.0}.get(mode, 0.5)
            return timing.sum() + w * loss.sum()
        p = z.sigmoid()
        if direct:
            return p[..., 1:]
        late = p[..., 0:1] * p[..., 1:2]
        path = p[..., 2:]
        if mode == "chain":
            path = torch.cat([path[..., :-1], path[..., -1:] * path[..., 3:4]], -1)
        return torch.cat([late, late * path], -1)

    for step, idx in enumerate(draws.unbind(1)):
        loss = forecast(run(idx, params), y[idx]) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 7), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = forecast(run(gpu(part), avg)).cpu().numpy()
    out[~b["eligible"]] = 0
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    return out


def main():
    torch.use_deterministic_algorithms(True)
    b = dataset()
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], 0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
