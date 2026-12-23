"""Competing first gun damage. Adapt reliefprior's fold-parallel
learner to joint categories with a categorical log score."""

import numpy as np
from crocoitelapisnet16 import LABEL, ROOT, build, development, g, sample
from crocoitereliefprior16 import F, tensor, torch

FILE = ROOT / "crocoitelapisrace-local.npz"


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
    bias = tensor(np.stack([y[h].mean(0) for h in tr])[:, None]).clamp(0.0001, 0.9999).log() * float(use_prior)
    x = tensor(x)
    y = tensor(y)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c + bias

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = -(run(ix, params, True).log_softmax(2) * y[ix]).sum()
        (loss / 256).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        pred = run(ids, avg, False).softmax(2).cpu().numpy()
        out = np.zeros((n, *y.shape), "f")
        for v, h, a in zip(out, te, pred, strict=True):
            v[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, make = build(z)
    q = out["q"]
    s = out["s"][q]
    with np.load(LABEL) as a:
        hit, back = a["hit"], a["back"]
        t = np.minimum(hit, back)
        race = np.select([hit < back, back < hit, t < 999], [1, 2, 3], 0)
        pre = a["off"][None] < t[:, None]
        own = (pre & a["look"]).any(1)
        rival = (pre & a["reply"]).any(1)
        access = own.astype(int) + rival * 2
        timing = np.select([t <= 64, t <= 96, t <= 160], [1, 2, 3], 0)
        guard = (pre & a["guard"]).any(1)
        cover = (pre & a["support"]).any(1)
        ally = guard.astype(int) + 2 * cover
    out["truth"] = race
    x = make("full")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, extra in dict(
            direct=q * 0, access=access, timing=timing, ally=ally, shuffle=np.random.default_rng(19).permutation(access)
        ).items():
            y = np.eye(4 if mode == "direct" else 16, dtype="f")[race + 4 * extra]
            p = fit(x, y, tr[:, s], te[:, s], 619, True).sum(0).reshape(len(q), -1, 4).sum(1)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            out[split + "_" + mode] = p
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
