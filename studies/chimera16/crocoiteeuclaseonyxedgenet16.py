"""Signed margin objectives on the lateral sightline model."""

import numpy as np
from crocoiteeuclasegarnetdata16 import SIDE
from crocoiteeuclasejaspernet16 import compile_process, exposure, gpu
from crocoiteeuclasekyaniteshot16 import OUT, SEEDS, SPLITS, torch
from crocoiteeuclasemicanet16 import integrate
from crocoiteeuclasenacrechain16 import graph

FILE = OUT / "crocoiteeuclaseonyxedgenet-local.npz"
from crocoiteeuclaseberylgatejoint16 import FILE as PRIOR
from crocoiteeuclaseberylgatejoint16 import fields, inputs
from crocoiteeuclasequartzlabel16 import FILE as LABEL

MODES = ("self", "pad", "none", "quarter", "four", "heavy", "signed", "volume", "ordered")


def labels():
    with np.load(LABEL) as f:
        return gpu(np.stack([f[k] for k in ("early", "late", "before", "after", "tie", "traded")], -1).astype("f"))


def balance(death, m, mode):
    # Independent marginal approximation for training only. Reverse T deaths
    # into T survival so the sum becomes 5 + CT deaths - T deaths.
    p = torch.cat([1 - death[..., :5], death[..., 5:]], -1)
    pm = torch.ones_like(p[..., :1])
    for a in p.split(1, -1):
        pm = torch.nn.functional.pad(pm * (1 - a), (0, 1)) + torch.nn.functional.pad(pm * a, (1, 0))
    if mode == "rank":
        k = torch.arange(10, device=p.device)
        return ((pm[..., :10].cumsum(-1) - (k >= 5 + m[..., None]).float()) ** 2).sum()
    if mode == "exact":
        return -pm.gather(-1, (5 + m.long()).unsqueeze(-1)).clamp_min(1e-8).log().sum()
    sign = torch.stack([pm[..., :5].sum(-1), pm[..., 5], pm[..., 6:].sum(-1)], -1)
    truth = (m.sign().unsqueeze(-1) == torch.arange(-1, 2, device=p.device)).float()
    return ((sign - truth) ** 2).sum()


def fit(b, split, mode, seed, supplement=None, sight=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    eligible = gpu(b["eligible"])
    margin = gpu((b["y"].any(2) @ SIDE).astype("f"))
    volume = gpu(b["y"].any(2).sum(1).astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    params.extend([new(x.shape[-1], 4), new(12, 4, 0.05)])
    if sight is not None:
        params.extend([new(x.shape[-1], 1), new(12, 1, 0.05)])
    aux = labels()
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
        code = hidden
        extra = (a @ w[5] + code @ w[6]).reshape(*idx.shape, 10, 5, 4)
        extra = extra.masked_fill(~eligible[idx].unsqueeze(-1), -50)
        forecast = None
        if sight is not None:
            forecast = (a @ w[7] + hidden @ w[8]).reshape(*idx.shape, 50) - 3
        return rate, side, order, extra, death, forecast

    def timing(o, label=None):
        gate = o[..., 0] - 4
        q = o[..., 1] + 1
        v = o[..., 2:] - 2.5
        if mode in ("any", "trade"):
            v = v[..., :1]
        if label is not None:
            hit = label[..., 0] + label[..., 1]
            loss = (
                torch.nn.functional.softplus(gate)
                - hit * gate
                + hit * torch.nn.functional.softplus(q)
                - label[..., 1] * q
            )
            if mode == "contact":
                return loss.sum()
            y = label[..., 2:4]
            if mode == "any":
                y = label[..., 2:5].sum(-1, keepdim=True)
            if mode == "trade":
                y = label[..., 5:]
            active = label[..., 1] if mode == "late" else hit
            weight = 2 if mode == "heavy" else 0.5
            return (loss + weight * (active * v.exp().sum(-1).log1p() - (v * y).sum(-1))).sum()
        p = gate.sigmoid() * q.sigmoid()
        help = v.exp() / (1 + v.exp().sum(-1, keepdim=True))
        if mode == "contact":
            help = help * 0
        if help.shape[-1] == 1:
            help = torch.cat([help, torch.zeros_like(help)], -1)
        return torch.cat([p.unsqueeze(-1), help], -1)

    for step, idx in enumerate(draws.unbind(1)):
        rate, side, order, extra, death, forecast = run(idx, params)
        s = side[..., 1] - side[..., 0]
        m = margin[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        first = order.exp().sum(-1).log1p() - (f[idx] * order).sum(-1)
        second = (f[idx] * (order.exp() @ allowed.T).log1p()).sum(-1) - (g[idx] * order).sum(-1)
        seq = first + second
        weight = 0.4
        binary = timing(extra, aux[idx])
        coeff = 0.5
        scale = {"none": 0, "quarter": 0.25, "four": 4, "heavy": 12, "signed": 4, "ordered": 4}.get(mode, 1)
        if mode in ("ordered", "exact", "rank", "direction", "orderonly"):
            weight = 2.0
        if mode in ("exact", "rank", "direction"):
            scale = 0
        joint = (
            scale * ((s - m) ** 2).sum()
            + hazard * (0.25 if mode == "signed" else 1.0)
            + weight * ((1 - tie[idx]) * seq).sum()
        )
        if mode in ("exact", "rank", "direction"):
            joint = joint + (2 if mode == "exact" else 6) * balance(death, m, mode)
        if mode == "volume":
            joint = joint + 3 * ((side.sum(-1) - volume[idx]) ** 2).sum()
        if supplement is not None:
            joint = joint + supplement(idx, rate, order, f[idx], tie[idx])
        if sight is not None:
            mask, label, weight_sight = sight
            joint = (
                joint
                + weight_sight * (mask[idx] * (torch.nn.functional.softplus(forecast) - label[idx] * forecast)).sum()
            )
        loss = (joint + coeff * binary) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 4), dtype="f")
    seq = np.zeros((len(x), 50), dtype="f")
    pred = np.zeros((*out.shape[:-1], 3), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        v, _, h, score, _, _ = run(gpu(part), avg)
        pred[part] = timing(score).cpu().numpy()
        out[part] = v.exp().cpu().numpy()
        seq[part] = h.exp().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    seq[~b["mask"].reshape(len(x), 50)] = 0
    pred[~b["eligible"]] = 0
    assert np.isfinite(pred).all() and pred[..., 1:].sum(-1).max() <= 1.00001
    return out, seq, pred


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    extras = fields(b)
    x = b.pop("x")
    call = compile_process(rosters=True)
    out = {}
    for mode in MODES:
        if mode in ("self", "pad"):
            with np.load(PRIOR) as a:
                out.update({k: a[k] for k in a if any(k.startswith(split + "_" + mode) for split in SPLITS)})
            continue
        b["x"] = np.concatenate([x, extras["self"]], -1)
        for split in SPLITS:
            draws = [fit(b, split, mode, seed) for seed in SEEDS]
            v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_aux"] = p
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
