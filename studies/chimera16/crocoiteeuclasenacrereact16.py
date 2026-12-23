"""A kills B. Estimate the multiplier on C killing A using C's
pre-landmark proximity to B, prior cue access and projection toward A."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasejaspernet16 import gpu
from crocoiteeuclasemicanet16 import OUT, SEEDS, SPLITS, data, torch
from crocoiteeuclasenacrechain16 import graph
from crocoitefeednet16 import events, sample

FILE = OUT / "crocoiteeuclasenacrereact-local.npz"
MODES = ("constant", "near", "cue", "wrong", "old", "access")


def views(b):
    z = sample()
    s = b["s"]
    x = z["x"][s, 4]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    perm = rotate(b["alive"])
    row = np.arange(len(s))[:, None, None]
    B = (np.arange(50) // 5)[:, None]
    A = 5 * (1 - B // 5) + (np.arange(50) % 5)[:, None]
    C = 5 * (B // 5) + np.arange(5)

    def make(mode):
        c = perm[:, C] if mode == "wrong" else C
        dist = np.linalg.norm(x[row, c, :3] - x[row, B, :3], axis=-1)
        near = np.exp(-dist / 550)
        if mode == "constant":
            return near * 0
        if mode == "near":
            return near
        path = b["x"][row, A, c % 5, 40:].reshape(len(s), 50, 5, 3, 4)
        access = path[..., 1].mean(3)
        if mode == "access":
            return access
        end = -40 if mode == "old" else 0
        distance = np.linalg.norm(x[row, c, :3] - x[row, A, :3], axis=-1)
        sound = np.maximum(
            (count("shot", end - 24, end, clock) > 0)[row, A] * np.exp(-distance / 1600),
            (count("step", end - 24, end, clock) > 0)[row, A] * np.exp(-distance / 650),
        )
        return np.maximum(sound, access) * near

    return {m: make(m).astype("f") for m in MODES}


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"].astype("f"))
    live = gpu(b["mask"].reshape(len(x), 50))
    first, second, target, tie, normal, reply, again = [gpu(v.astype("f")) for v in graph(b)]
    signal = gpu(b["signal"])
    u = np.arange(50) // 5
    a = (1 - u // 5) * 5 + np.arange(50) % 5
    link = gpu(a[:, None] * 5 + np.arange(5))
    ok = gpu((u[:, None] % 5 != np.arange(5)).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05), new(1, 2)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        raw = z.reshape(*idx.shape, 50, 4) - 3
        raw = raw.clamp(-24, 10).masked_fill(~live[idx].unsqueeze(-1), -40)
        one, two, ret, repeat = raw.unbind(-1)
        e = one.exp()
        p = e / (1 + e.sum(-1, keepdim=True))
        a = e @ (normal + again).T
        shift = w[3][:, :, 0, None, None] + signal[idx] * w[3][:, :, 1, None, None]
        c = (e[:, :, link] * ok * shift.exp()).sum(-1)
        denom = 1 + a + c
        pred = (p * c / denom).sum(-1)
        return pred, p.sum(-1), (p * (a + c) / denom).sum(-1), one, shift, denom

    for step, idx in enumerate(draws.unbind(1)):
        prob, _, _, one, shift, denom = run(idx, params)
        f = first[idx]
        s = second[idx]
        l1 = one.exp().sum(-1).log1p() - (f * one).sum(-1)
        observed = (f * denom.log()).sum(-1)
        bonus = ((s[:, :, link] * ok * shift).sum(-1) * f).sum(-1)
        l2 = observed - (s * one).sum(-1) - bonus
        loss = ((1 - tie[idx]) * (l1 + l2)).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a0, w in zip(avg, params, strict=True):
                a0 += w.detach() / 150
    out = np.zeros((len(x), 3), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = torch.stack(run(gpu(part), avg)[:3], -1).cpu().numpy()
    assert np.isfinite(out).all() and (out[:, 0] <= out[:, 2] + 1e-6).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    b = data()
    cues = views(b)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            b["signal"] = cues[mode]
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = v[:, 0]
            out[split + "_" + mode + "_law"] = v
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
