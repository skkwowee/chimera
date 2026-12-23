"""First and second ordered gun-death links with a learned response bonus.
No future death or identity is passed to the network at prediction time."""

import numpy as np
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasejaspernet16 import gpu
from crocoiteeuclasemicanet16 import OUT, SEEDS, SPLITS, data, torch

FILE = OUT / "crocoiteeuclasenacrechain-local.npz"
MODES = ("shared", "role", "heads", "both", "joint", "direct")


def graph(b):
    i, g, t, valid, tie = order(b)
    links = 5 * i[:, :2] + g[:, :2] % 5
    first = (t[:, 0] <= 128)[:, None] & (np.arange(50) == links[:, 0, None])
    second = valid[:, None] & (np.arange(50) == links[:, 1, None])
    u = np.arange(50) // 5
    v = (1 - u // 5) * 5 + np.arange(50) % 5
    active = (u[:, None] != u) & (u[:, None] != v)
    reply = active & (v[:, None] == u)
    again = active & (v[:, None] == v)
    normal = active & ~reply & ~again
    target = valid & (i[:, 1] == g[:, 0])
    np.testing.assert_array_equal(target, valid & reply[links[:, 0], links[:, 1]])
    return first, second, target, tie, normal, reply, again


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"].astype("f"))
    live = gpu(b["mask"].reshape(len(x), 50))
    first, second, target, tie, normal, reply, again = [gpu(v.astype("f")) for v in graph(b)]

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        raw = z.reshape(*idx.shape, 50, 4) - 3
        raw = raw.clamp(-24, 10).masked_fill(~live[idx].unsqueeze(-1), -40)
        one, two, ret, repeat = raw.unbind(-1)
        if mode in ("shared", "role"):
            two = one
        if mode in ("shared", "heads"):
            ret = repeat = two
        e = one.exp()
        p = e / (1 + e.sum(-1, keepdim=True))
        a = two.exp() @ normal.T
        c = ret.exp() @ reply.T
        d = repeat.exp() @ again.T
        denom = 1 + a + c + d
        pred = (p * c / denom).sum(-1)
        return pred, p.sum(-1), (p * (a + c + d) / denom).sum(-1), one, two, ret, repeat, denom

    for step, idx in enumerate(draws.unbind(1)):
        prob, _, _, one, two, ret, repeat, denom = run(idx, params)
        f = first[idx]
        s = second[idx]
        l1 = one.exp().sum(-1).log1p() - (f * one).sum(-1)
        observed = (f * denom.log()).sum(-1)
        l2 = observed - (s * (two * (f @ normal) + ret * (f @ reply) + repeat * (f @ again))).sum(-1)
        binary = torch.nn.functional.binary_cross_entropy(prob.clamp(1e-8, 1 - 1e-6), target[idx], reduction="none")
        loss = (
            (1 - tie[idx])
            * ((0 if mode == "direct" else 1) * (l1 + l2) + (3 if mode in ("direct", "joint") else 0) * binary)
        ).sum() / 32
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
    out = {}
    for split in SPLITS:
        for mode in MODES:
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = v[:, 0]
            out[split + "_" + mode + "_law"] = v
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
