"""A shared network with a single contest per opponent. Name exactly
one winning slot, no sampled opening, or ambiguous/late relief.
Mask unavailable players before softmax. Training uses only live slots."""

import numpy as np
from crocoiterescuenet16 import F, tensor
from crocoitetakeaim16 import ROOT, build, development, g, sample, torch

FILE = ROOT / "crocoitetakerace-policy-local.npz"


def fit(x, live, y, tr, te, seed, aux):
    torch.manual_seed(seed)
    n = len(tr)

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(x.shape[2] + 1, 20), layer(20, y.shape[2] + 1), layer(x.shape[2] + 1, y.shape[2] + 1)]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.85, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    vec = [x[h][live[h]] for h in tr]
    mu = tensor(np.stack([z.mean(0) for z in vec])[:, None, None])
    sd = tensor(np.stack([z.std(0) for z in vec])[:, None, None]).clamp_min(0.03)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (240, 96)) for h in tr]))
    x = tensor(x)
    active = tensor(live.astype("f"))
    target = y[:, :, 0]
    seen = y[:, :, 1].sum(1) > 0
    label = np.where(target.sum(1) > 0, target.argmax(1), np.where(seen, 5, 6))
    label = tensor(label.astype(np.int64))
    y = tensor(y)

    def run(ix, pars, train):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5).flatten(1, 2)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        out = (F.dropout(F.silu(z @ a), 0.28, train) @ b + z @ c).reshape(n, -1, 5, b.shape[2])
        raw = out[:, :, :, 0] - 3.3 - (1 - active[ix]) * 100
        tie = out[:, :, :, 1] - (1 - active[ix]) * 100
        amb = tie.amax(2, keepdim=True) - 4.2
        return torch.cat([raw, amb, torch.zeros_like(amb)], 2), out[:, :, :, 2:] - 2.2

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        raw, extra = run(ix, params, True)
        loss = F.cross_entropy(raw.flatten(0, 1), label[ix].flatten(), reduction="sum")
        if aux:
            loss = (
                loss
                + 0.18
                * (
                    F.binary_cross_entropy_with_logits(extra, y[ix][:, :, :, 1:], reduction="none")
                    * active[ix][:, :, :, None]
                ).sum()
            )
        (loss / 96).backward()
        opt.step()
        if step >= 120:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 120)
    with torch.no_grad():
        out = np.zeros((len(live), 7), "f")
        for start in range(0, te.sum(1).max(), 512):
            ids = tensor(np.stack([np.resize(np.flatnonzero(h), start + 512)[start:] for h in te]))
            pred = run(ids, avg, False)[0].softmax(2).cpu().numpy()
            for i, h in enumerate(te):
                b = np.flatnonzero(h)[start : start + 512]
                out[b] = pred[i, : len(b)]
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-5)
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    ix = np.flatnonzero(a["vacant"])
    q, r = np.unique(a["q"][ix], return_inverse=True)
    w = a["w"][ix] % 5
    anchor = a["w"][ix] == a["v"][ix]
    b = ix[anchor]
    np.testing.assert_array_equal(q, a["q"][b])
    s = a["s"][b]
    live = np.zeros((len(s), 5), bool)
    live[r, w] = True
    targets = a["y"][ix]
    solo = np.where(anchor, targets[:, 15], targets[:, 18])
    labels = np.c_[solo, targets[:, [14, 2, 5, 6, 9, 16, 17]]]
    y = np.zeros((len(s), 5, labels.shape[1]), "f")
    y[r, w] = labels
    assert (y[:, :, 0].sum(1) <= 1).all()
    bank = dict(q=q, s=s, ix=ix, r=r, w=w, live=live, y=y, anchor=anchor)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("edge", "base", "direct", "full"):
            if split != "strict" and mode in ("full", "direct"):
                continue
            mat = make("edge" if mode == "direct" else mode)
            x = np.zeros((len(s), 5, mat.shape[1]), "f")
            x[r, w] = mat[ix]
            pred = np.mean([fit(x, live, y, tr[:, s], te[:, s], seed, mode != "direct") for seed in (461, 462)], 0)
            bank[split + "_" + mode] = pred
            print(split, mode, pred.mean(0), flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
