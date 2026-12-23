"""Joint first-two link likelihood plus signed advantage supervision.
Aggregate the two ordered victim sides without enumerating future labels."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import gpu
from crocoiteeuclasemicanet16 import OUT, SEEDS, SPLITS, data, torch
from crocoiteeuclasenacrechain16 import graph

FILE = OUT / "crocoiteeuclasenacretwo-local.npz"
MODES = ("shared", "unit", "double", "heavy", "full", "quiet", "role")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"].astype("f"))
    live = gpu(b["mask"].reshape(len(x), 50))
    first, second, target, tie, normal, reply, again = [gpu(v.astype("f")) for v in graph(b)]
    sign = gpu(np.repeat(SIDE, 5).astype("f"))
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))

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
        two = one
        if mode != "role":
            ret = repeat = two
        e = one.exp()
        p = e / (1 + e.sum(-1, keepdim=True))
        a = two.exp() @ normal.T
        c = ret.exp() @ reply.T
        d = repeat.exp() @ again.T
        denom = 1 + a + c + d
        pred = (p * c / denom).sum(-1)
        # First victim T or CT and second on the same or opposite side.
        same = two.exp() @ (normal * (sign[:, None] == sign)).T + d
        other = (a + c + d - same).clamp(min=0)
        single = p / denom
        both = (single * other).sum(-1)
        twice = single * same
        diff = (single + 2 * twice) @ sign

        def splitmass(x):
            return x[..., :25].sum(-1), x[..., 25:].sum(-1)

        probs = torch.stack([pred, (1 + e.sum(-1)).reciprocal(), *splitmass(single), *splitmass(twice), both], -1)
        return probs, diff, one, two, ret, repeat, denom

    for step, idx in enumerate(draws.unbind(1)):
        prob, diff, one, two, ret, repeat, denom = run(idx, params)
        f = first[idx]
        s = second[idx]
        l1 = one.exp().sum(-1).log1p() - (f * one).sum(-1)
        observed = (f * denom.log()).sum(-1)
        l2 = observed - (s * (two * (f @ normal) + ret * (f @ reply) + repeat * (f @ again))).sum(-1)
        label = margin[idx] if mode == "full" else (f + s) @ sign
        penalty = (diff - label) ** 2
        if mode == "quiet":
            penalty = penalty + (prob[..., 1] - (1 - f.sum(-1))) ** 2
        weight = {"shared": 0.0, "double": 2.0, "heavy": 4.0}.get(mode, 1.0)
        loss = ((1 - tie[idx]) * (l1 + l2 + weight * penalty)).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a0, w in zip(avg, params, strict=True):
                a0 += w.detach() / 150
    out = np.zeros((len(x), 7), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg)[0].cpu().numpy()
    np.testing.assert_allclose(out[:, 1:].sum(1), 1, atol=1e-6)
    assert (out[:, 0] <= out[:, 6] + 1e-6).all()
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
