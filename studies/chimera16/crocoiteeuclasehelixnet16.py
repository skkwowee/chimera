"""Time-varying gun death intensity on directed live rival links.
An observed death stops the actor's risk time as a victim or shooter.
A no-event outcome lasts to the fixed deadline even if play ends early."""

import numpy as np
from crocoiteeuclasegarnetnet16 import DATA, ROOT, SEEDS, SPLITS, gpu, torch

FILE = ROOT / "crocoiteeuclasehelixnet-local.npz"
MODES = ("fixed", "clock", "blind", "reverse", "linear", "quarter")


def exposure(b, bins, mode):
    lag = b["lag"].clip(max=128)
    i = np.arange(10)
    j = (1 - i[:, None] // 5) * 5 + np.arange(5)
    end = np.minimum(lag[:, :, None], lag[:, j])
    if mode == "blind":
        end = np.broadcast_to(lag[:, :, None], end.shape)
    a, u, v = np.where(b["y"])
    assert (b["lag"][a, u] < b["lag"][a, j[u, v]]).all()
    width = 128 // bins
    start = np.arange(bins) * width
    duration = (end[:, :, :, None] - start).clip(0, width) / width
    event = b["y"][:, :, :, None] & (((lag[:, :, None, None] - 1) // width) == np.arange(bins))
    assert event.sum() == b["y"].sum() and (duration[event] > 0).all()
    return duration.astype("f"), event.astype("f")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = {"fixed": 1, "quarter": 8}.get(mode, 4)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, bins, mode))
    live = gpu(b["mask"])

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    deep = mode != "linear"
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
            raw = raw + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[2]
        # Smoothly limit the log intensity at unusually large values.
        logits = raw.reshape(*idx.shape, 10, 5, bins) - 3 - np.log(bins)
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
    out = np.zeros((len(x), 10, 5, bins), dtype="f")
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
            if mode == "reverse":
                continue
            out[split + "_" + mode] = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
