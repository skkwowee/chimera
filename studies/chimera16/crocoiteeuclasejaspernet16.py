"""Directed pre-landmark damage and actor timing on matched live links."""

import numpy as np
from crocoiteeuclasehelixlaw16 import compile_process, predict
from crocoiteeuclaseindigonet16 import DATA, OUT, RAY, SEEDS, SPLITS, design, exposure, gpu, torch
from crocoitefeednet16 import events, sample

FILE = OUT / "crocoiteeuclasejaspernet-local.npz"
MODES = ("zero", "damage", "fire", "both", "old", "wrong")


def extra(b):
    z = sample()
    s = b["s"]
    np.testing.assert_array_equal(z["p"][s], b["killer"])
    count = events(z)
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    k = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 0) & (hp > 0)
    stream = np.sort((r[k].astype(np.int64) * 100 + src[k] * 10 + dst[k]) * 10**7 + t[k])
    base = z["r"][s].astype(np.int64) * 100
    tick = z["t"][s]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    clock = (base[:, None] + np.arange(10)) * 10**7 + tick[:, None]

    def window(hi):
        def hit(a, c):
            stamp = (base[:, None, None] + 10 * a + c) * 10**7 + tick[:, None, None] + hi
            loc = np.searchsorted(stream, stamp, "right")
            lag = np.where(loc > 0, stamp - stream[loc - 1], 10**7)
            return [(lag < bound) for bound in (6, 16, 40)]

        dmg = np.stack(hit(j, i) + hit(i, j), -1)
        fire = np.stack(
            [
                count(name, hi - lo, hi - end, clock) > 0
                for name in ("shot", "step")
                for lo, end in [(6, 0), (16, 6), (40, 16)]
            ],
            -1,
        )
        sound = np.concatenate([fire[:, j], np.broadcast_to(fire[:, i], fire[:, j].shape)], -1)
        return dmg, sound, np.concatenate([dmg, sound], -1)

    dmg, sound, x = window(0)
    zero = np.zeros_like(x)
    return dict(
        zero=zero,
        damage=np.concatenate([dmg, np.zeros_like(sound)], -1),
        fire=np.concatenate([np.zeros_like(dmg), sound], -1),
        both=x,
        old=window(-40)[2],
        wrong=np.roll(x.reshape(len(s), 2, 5, 5, -1), 1, (2, 3)).reshape(x.shape),
    )


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    bins = 4
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, bins, mode))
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
    call = compile_process()
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    base = b["x"]
    features = extra(b)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, features[mode]], -1)
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
