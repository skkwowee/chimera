"""Competing paths. For each interval distinguish plant by eventual winner
and unplanted end by winner. Final two leaves remain open by winner."""

from crocoitemapsitenet16 import cohort
from crocoitepulsevalue16 import updated


def labels(d, z, b, lag):
    win = d.win.to_numpy()[b["r"]].astype(np.int64)
    end = z["remaining"][cohort(z)].astype(float) - 16
    assert (end >= 0).all() and (lag > 0).all()
    tick = np.minimum(lag, end)
    bucket = np.searchsorted(np.array([8, 12, 20]) * 64, tick)
    return 4 * bucket + 2 * ((end < lag) & (bucket < 3)) + win


def project(p, h):
    a = p[:, : 4 * h].reshape(len(p), h, 4).sum(1)
    return np.c_[a[:, :2].sum(1), a[:, 2:], p[:, 4 * h : 14].sum(1)]


import numpy as np
from crocoitemapcarrier16 import development, features, g, sample, setup
from crocoitemapsitenet16 import ROOT, tensor, torch

FILE = ROOT / "crocoiteracenet-race-local.npz"
F = torch.nn.functional


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    hidden, head, skip = layer(d, 32), layer(32, 15), layer(d, 15)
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
        return torch.cat([p[:, :, :14].softmax(2), p[:, :, 14:].sigmoid()], 2)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = run(ix, params, True)
        label = y[ix]
        target = label % 2
        direct = F.binary_cross_entropy_with_logits(p[:, :, 14], target.float(), reduction="sum")
        if mode == "direct":
            loss = direct
        elif mode == "flat":
            code = torch.where(label >= 8, 4 + target, label % 4)
            loss = F.cross_entropy(p[:, :, :6].flatten(0, 1), code.flatten(), reduction="sum")
        else:
            loss = F.cross_entropy(p[:, :, :14].flatten(0, 1), label.flatten(), reduction="sum")
            if mode == "both":
                loss = loss + direct
        (loss / 128).backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():
        width = te.sum(1).max()
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), width) for h in te]))
        raw = run(ids, avg, False)
        p = prob(raw).cpu().numpy()
        if mode == "flat":
            p[:, :, :14] = 0
            p[:, :, :4] = raw[:, :, :6].softmax(2)[:, :, :4].cpu().numpy()
            p[:, :, 12:14] = raw[:, :, :6].softmax(2)[:, :, 4:].cpu().numpy()
        out = np.zeros((len(y), 15))
        for h, a in zip(te, p, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, _, _, lag = setup(z)
    xx = features(d, z)
    xx["base"] = updated(d, z)[cohort(z)]
    y = tensor(labels(d, z, b, lag))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("full", "both", "direct", "flat", "swap", "route", "base", "still", "blind", "noselect"):
            if split != "strict" and mode in ("still", "blind", "noselect"):
                continue
            x = xx.get(mode, xx["full"]).astype("f")
            p = np.mean([fit(x, y, tr, te, s, mode) for s in (421, 422, 423)], 0)
            b[split + "_" + mode] = p[:, -1:] if mode == "direct" else p if mode == "both" else p[:, :14]
            print(split, mode, p[:, 1:14:2].sum(1).mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
