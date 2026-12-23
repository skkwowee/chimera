"""Fold-specific intercepts for rare events. Match training duration,
draws and initialization across history controls at the +32 snapshot."""

import numpy as np
from crocoitereliefnet16 import ROOT, development, features, g, sample, torch
from crocoiterescuenet16 import F, tensor

FILE = ROOT / "crocoitereliefprior-graph-local.npz"


def fit(x, y, tr, te, seed, use_prior):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 32), layer(32, y.shape[1]), layer(d, y.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (320, 256)) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    bias = tensor(np.stack([y[h].mean(0) for h in tr])[:, None]).clamp(0.0001, 0.9999).logit() * float(use_prior)
    x = tensor(x)
    y = tensor(y)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c + bias

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(run(ix, params, True), y[ix], reduction="sum")
        (loss / 256).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        pred = run(ids, avg, False).sigmoid().cpu().numpy()
        out = np.zeros((n, *y.shape), "f")
        for v, h, a in zip(out, te, pred, strict=True):
            v[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = features(z)
    s = a["s"][a["q"]]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "zero", "copy", "wrong", "peer", "direct", "flat"):
            if split != "strict" and mode in ("direct", "last", "reverse", "peer"):
                continue
            x = make(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, mode != "flat").sum(0) for seed in (701, 702)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
