"""Two phases: until the next gun death, and after it.
Train on actual exposure. At forecast time the transition is latent."""

import numpy as np
from crocoiteeuclasehelixnet16 import DATA, ROOT, SEEDS, SPLITS, exposure, gpu, torch

FILE = ROOT / "crocoiteeuclasehelixpulse-local.npz"
MODES = ("level", "shift", "separate", "first", "react")


def phases(b, bins):
    length, y = exposure(b, bins, "clock")
    lag = np.where(b["alive"], b["lag"], 129)
    first = lag.min(1)
    width = 128 // bins
    before = ((first[:, None] - np.arange(bins) * width) / width).clip(0, 1)
    time = np.minimum(length, before[:, None, None, :])
    event = y * (lag == first[:, None])[:, :, None, None]
    return np.concatenate([time, length - time], 3).astype("f"), np.concatenate([event, y - event], 3)


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = 4
    x = gpu(b["x"])
    length, y = map(gpu, phases(b, bins))
    live = gpu(b["mask"])

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    size = bins * 2 if mode == "separate" else bins
    params = [new(40, size), new(40, 12, 40**-0.5), new(12, size, 0.05)]
    if mode in ("level", "shift", "react"):
        params.append(new(40, 1))
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        raw = inputs @ weights[0]
        hidden = torch.nn.functional.silu(inputs @ weights[1])
        raw = raw + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[2]
        if mode == "level":
            delta = weights[3][:, :1, :]
        elif mode == "shift":
            delta = inputs @ weights[3]
        elif mode == "react":
            delta = inputs[:, :, [0, 2, 3, 4, 9, 11, 13, 30, 31, 32, 33, 38, 39]] @ weights[3][:, :13]
        if mode == "first":
            raw = torch.cat([raw, raw.detach()], 2)
        elif mode != "separate":
            raw = torch.cat([raw, raw + delta], 2)
        # Smoothly limit the log intensity at unusually large values.
        logits = raw.reshape(*idx.shape, 10, 5, 2 * bins) - 3 - np.log(bins)
        return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)

    for step, idx in enumerate(draws.unbind(1)):
        lograte = run(idx, params, True)
        loss = (lograte.exp() * length[idx] - lograte * y[idx]).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 2 * bins), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg, False).exp().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a:
        b = dict(a)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
