"""Partition engagement, decisive outcome, winner and return kill.
The path likelihood masks irrelevant decisions within each training batch.
No selected outcome is required at inference."""

import numpy as np
from crocoitespodumenenet16 import ROOT, build, development, g, sample, torch
from torch.nn import functional as F

FILE = ROOT / "crocoitespodumenetree-local.npz"


def tensors(y):
    safe, traded, lost, scrap, quiet = y[:, :5].T
    kill = safe + traded
    decisive = kill + lost
    engage = decisive + scrap
    yy = np.c_[engage, decisive, kill, traded]
    mask = np.c_[np.ones_like(engage), engage, decisive, kill]
    assert np.all(yy <= mask)
    return yy, mask


def decode(p):
    e, d, k, t = p[:, :4].T
    return np.c_[e * d * k * (1 - t), e * d * k * t, e * d * (1 - k), e * (1 - d), 1 - e]


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1
    flat = mode == "flat"
    labels, mask = tensors(y)
    if flat:
        labels = y[:, :5]
        mask = np.ones_like(labels)

    def gpu(v):
        return torch.as_tensor(v, device="cuda")

    def layer(i, j):
        return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") / i**0.5)

    m = labels.shape[1]
    params = [layer(d, 32), layer(32, m), layer(d, m)]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(p) for p in params]
    rng = np.random.default_rng(seed)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(h), (320, 256)) for h in tr]))
    mu = gpu(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = gpu(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    prior = np.stack([labels[h].sum(0) / mask[h].sum(0) for h in tr])[:, None]
    bias = gpu(prior).clamp(0.0001, 0.9999)
    bias = bias.log() if flat else bias.logit()
    x, lab, weight = map(gpu, (x, labels, mask))

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c + bias

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        if flat:
            loss = -(lab[ix] * F.log_softmax(logits, dim=2)).sum()
        else:
            loss = (F.binary_cross_entropy_with_logits(logits, lab[ix], reduction="none") * weight[ix]).sum()
        (loss / 256).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        ids = gpu(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        v = run(ids, avg, False)
        p = (v.softmax(2) if flat else v.sigmoid()).cpu().numpy()
        out = np.zeros((len(y), 5), "f")
        assert np.all(te.sum(0) == 1)
        for h, a in zip(te, p, strict=True):
            v = a[: h.sum()]
            out[h] = v if flat else decode(v)
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    i = a["s"][a["q"]]
    np.testing.assert_array_equal(decode(tensors(a["y"])[0]), a["y"][:, :5])
    inputs = {k: make(k) for k in ("full", "static", "others", "wrong", "stale", "solo", "mute")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [
            *inputs.items(),
            ("flat", inputs["full"]),
            ("replica", inputs["full"]),
            ("flat2", inputs["full"]),
        ]:
            kind = "flat" if mode.startswith("flat") else "tree"
            seed = 919 if mode in ("replica", "flat2") else 907
            a[split + "_" + mode] = fit(x, a["y"], tr[:, i], te[:, i], seed, kind)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
