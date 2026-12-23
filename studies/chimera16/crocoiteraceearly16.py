"""Pure event forecasts. Do not label ongoing or planted rounds by eventual winner."""

from crocoitemapsitenet16 import cohort
from crocoitepathclear16 import designs
from crocoitepulsevalue16 import updated


def labels(d, z, b, lag):
    y = d.win.to_numpy()[b["r"]].astype(np.int64)
    end = z["remaining"][cohort(z)] - 16
    clock = np.minimum(end, lag)
    bucket = np.searchsorted(np.array([2, 4, 8, 12]) * 64, clock)
    return np.minimum(12, 3 * bucket + np.where(lag <= end, 0, 1 + y))


def project(p, h):
    return np.c_[p[:, : 3 * h].reshape(len(p), h, 3).sum(1), p[:, 3 * h :].sum(1)]


import numpy as np
from crocoitemapcarrier16 import development, g, sample, setup
from crocoitemapsitenet16 import ROOT, tensor, torch

FILE = ROOT / "crocoiteraceearly-priority-local.npz"
F = torch.nn.functional


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    hidden, head, skip = layer(d, 32), layer(32, 13), layer(d, 13)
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
        if mode == "flat":
            out = torch.zeros_like(p)
            out[:, :, :4] = p[:, :, :4].softmax(2)
            return out
        return p.softmax(2)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = run(ix, params, True)
        label = y[ix]
        if mode == "flat":
            label = torch.where(label >= 9, 3, label % 3)
            p = p[:, :, :4]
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
        out = np.zeros((len(y), 13))
        for h, a in zip(te, p, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, _, _, lag = setup(z)
    xx = designs(d, z)
    xx["base"] = updated(d, z)[cohort(z)]
    xx["flat"] = xx["base"]
    xx["repeat"] = xx["base"]
    xx["state"] = np.c_[xx["base"][:, :16], xx["base"][:, -7:]]
    y = tensor(labels(d, z, b, lag))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("base", "repeat", "flat", "full", "carrier", "distance", "wrong", "state"):
            x = xx[mode].astype("f")
            seeds = (581, 582, 583) if mode == "repeat" else (421, 422, 423)
            p = np.mean([fit(x, y, tr, te, s, mode) for s in seeds], 0)
            b[split + "_" + mode] = p
            print(split, mode, p.mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
