"""Forecast unopposed angles alongside ordered gun kills and continuous hazards."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import compile_process, exposure, gpu
from crocoiteeuclasekyaniteshot16 import DATA, OUT, RAY, SEEDS, SPLITS, design, torch
from crocoiteeuclasemicanet16 import integrate
from crocoiteeuclasenacrechain16 import graph

FILE = OUT / "crocoiteeuclasespinelnet-local.npz"
from crocoiteeuclaserubypeak16 import FILE as CUE
from crocoiteeuclasespinelangle16 import FILE as ANGLE

MODES = ("open", "delayed", "sustain", "lethal", "still", "attack", "away", "wrong")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    eligible = gpu(b["eligible"])
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    aux = gpu(b[mode].astype("f"))
    f, g, _, tie, normal, reply, again = [gpu(v.astype("f")) for v in graph(b)]
    allowed = normal + reply + again
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0]
        hidden = torch.nn.functional.silu(a @ w[1])
        z = z + hidden @ w[2]
        logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
        rate = (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)
        death = 1 - (-rate.exp().sum((3, 4))).exp()
        side = death.reshape(*idx.shape, 2, 5).sum(-1)
        order = (a @ w[3] + hidden @ w[4]).reshape(*idx.shape, 50).clamp(-20, 12) - 3
        order = order.masked_fill(~live[idx].flatten(2), -50)
        extra = (a @ w[5] + hidden @ w[6]).reshape(*idx.shape, 10, 5) - 4
        return rate, side[..., 1] - side[..., 0], order, extra.masked_fill(~eligible[idx], -50)

    for step, idx in enumerate(draws.unbind(1)):
        rate, s, order, extra = run(idx, params)
        m = margin[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        first = order.exp().sum(-1).log1p() - (f[idx] * order).sum(-1)
        second = (f[idx] * (order.exp() @ allowed.T).log1p()).sum(-1) - (g[idx] * order).sum(-1)
        seq = first + second
        weight = 0.4
        binary = torch.nn.functional.binary_cross_entropy_with_logits(extra, aux[idx], reduction="sum")
        loss = (((s - m) ** 2).sum() + hazard + 0.5 * binary + weight * ((1 - tie[idx]) * seq).sum()) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 4), dtype="f")
    seq = np.zeros((len(x), 50), dtype="f")
    pred = np.zeros_like(out[:, :, :, 0])
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        v, _, h, score = run(gpu(part), avg)
        pred[part] = score.sigmoid().cpu().numpy()
        out[part] = v.exp().cpu().numpy()
        seq[part] = h.exp().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    seq[~b["mask"].reshape(len(x), 50)] = 0
    pred[~b["eligible"]] = 0
    return out, seq, pred


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    with np.load(ANGLE) as a, np.load(CUE) as c:
        b["x"] = np.concatenate([b["x"], c["peak"]], -1)
        b.update(dict(a))
        b["kill"] = b["y"]
    call = compile_process(rosters=True)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            draws = [fit(b, split, mode, seed) for seed in SEEDS]
            v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_aux"] = p
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
