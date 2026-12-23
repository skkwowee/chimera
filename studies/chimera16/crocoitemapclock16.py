"""Can joint plant timing beat a binary target with identical carrier features?"""

import numpy as np
from crocoitemapcarrier16 import development, features, g, sample, setup
from crocoitemapsitenet16 import ROOT, tensor, torch

FILE = ROOT / "crocoitemapclock-hazard-local.npz"
F = torch.nn.functional


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    hidden, head, skip = layer(d, 32), layer(32, 5), layer(d, 5)
    params = [hidden, head, skip]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (280, 128)) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    x = tensor(x)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c

    def prob(p):
        if mode == "binary":
            return p[:, :, 0].sigmoid()
        if mode == "hazard":
            return 1 - (1 - p[:, :, :3].sigmoid()).prod(2)
        return p.softmax(2)[:, :, :3].sum(2)

    bins = torch.arange(4, device="cuda")
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = run(ix, params, True)
        label = y[ix]
        if mode == "binary":
            loss = F.binary_cross_entropy_with_logits(p[:, :, 0], (label < 3).float(), reduction="sum")
        elif mode == "hazard":
            v = F.binary_cross_entropy_with_logits(p[:, :, :4], (label[:, :, None] == bins).float(), reduction="none")
            loss = (v * (label[:, :, None] >= bins)).sum()
        else:
            loss = F.cross_entropy(p.flatten(0, 1), label.flatten(), reduction="sum")
        (loss / 128).backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():
        width = te.sum(1).max()
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), width) for h in te]))
        p = prob(run(ids, avg, False)).cpu().numpy()
        out = np.zeros(len(y))
        for h, a in zip(te, p, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, _, _, lag = setup(z)
    xx = features(d, z)
    y = tensor(np.searchsorted(np.array([4, 8, 12, 20]) * 64, lag))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("binary", "hazard", "timing", "swap", "route", "noselect"):
            x = xx.get(mode, xx["full"]).astype("f")
            p = np.mean([fit(x, y, tr, te, s, mode) for s in (421, 422, 423)], 0)
            b[split + "_" + mode] = p
            print(split, mode, p.mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
