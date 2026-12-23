"""Competing first victim and reply sources. Victim masking only in training.
At inference integrate over all candidate victims using held predictions."""

import numpy as np
from crocoitebondscore16 import OUT
from crocoiteeuclaseexitnet16 import GRID, ROOT, development, g, sample, torch, transform
from crocoiteeuclaseexitreturn16 import outcome

F = torch.nn.functional
FILE = ROOT / "crocoiteeuclasechainnet-local.npz"


def victim(a, z):
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, t, src, dst, gun, kind, hp = f["events"].T
    q = a["s"][a["q"]]
    clock = (100 * z["r"][q].astype(np.int64) + a["u"]) * 10**7 + z["t"][q] + 32 * (a["j"] + 1)
    ix = np.flatnonzero((gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 1))
    keys = (rnd[ix].astype(np.int64) * 100 + src[ix]) * 10**7 + t[ix]
    order = np.argsort(keys, kind="stable")
    pos = np.searchsorted(keys[order], clock, "right")
    who = np.r_[dst[ix[order]], -1][pos]
    label = (a["v"] == who[:, None]) & (a["kill"][:, None] <= 64)
    np.testing.assert_array_equal(label.sum(1), a["y"][:, 0])
    return label


def fit(x, y, live, tr, te, seed, observed=None):
    torch.manual_seed(seed)
    n = len(tr)
    d = x.shape[-1] + 1
    m = y.shape[-1]

    def gpu(v):
        return torch.as_tensor(v, device="cuda")

    def layer(left, right):
        return torch.nn.Parameter(torch.randn(n, left, right, device="cuda") / left**0.5)

    params = [layer(d, 32), layer(32, m), layer(d, m)]
    opt = torch.optim.AdamW(params, lr=0.012, weight_decay=0.7, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    rng = np.random.default_rng(seed)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(h), (240, 96)) for h in tr]))
    prior = gpu(np.stack([y[h].sum(1).mean(0) for h in tr])[:, None, None]).clamp(0.0001, 0.9999).logit() - 1.4
    x, lab, mask = map(gpu, (x, y, live))
    training_mask = mask if observed is None else gpu(observed)

    def run(ix, weights, training):
        a, b, c = weights
        z = x[ix].flatten(1, 2)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        scores = (F.dropout(F.silu(z @ a), 0.25, training) @ b + z @ c).view(n, -1, x.shape[1], m)
        return (scores + prior).masked_fill(~(training_mask if training else mask)[ix].unsqueeze(3), -100.0)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        loss = (torch.log1p(logits.exp().sum(2)) - (logits * lab[ix]).sum(2)).sum() / 96
        loss.backward()
        opt.step()
        if step >= 120:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 120)
    with torch.no_grad():
        out = np.zeros_like(y)
        ids = np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te])
        pred = np.concatenate(
            [
                run(gpu(piece), avg, False).cpu().numpy()
                for piece in np.array_split(ids, 1 + ids.shape[1] // 128, axis=1)
            ],
            axis=1,
        )
        assert np.all(te.sum(0) == 1)
        for h, v in zip(te, pred, strict=True):
            out[h] = v[: h.sum()]
        assert np.isfinite(out).all()
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a:
        v = victim(a, z)
        y = outcome(a, z)
        assert not y[v].any()
        live = a["live"]
        frag = v.any(1)
        i = a["s"][a["q"]]
        out = dict(v=v, y=y)
        xx = {k: transform(a, k) for k in ("full", "wrong", "mute", "freeze", "solo", "stale")}
        aux = np.concatenate([v[:, :, None], y, a["pair"][:, :, [6, 7]]], 2).astype("f")
        assert np.all(aux.sum(1)[:, :6] <= 1)
        aux[:, :, 6] *= (aux[:, :, 6].sum(1) <= 1)[:, None]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        key = split + "_"
        out[key + "direct"] = fit(xx["full"], aux, live, tr[:, i], te[:, i], 932)
        for mode, x in [*xx.items(), ("open", xx["full"])]:
            mask = live if mode == "open" else live & ~v
            out[key + mode] = fit(x, y, live, tr[:, i] & frag, te[:, i], 911, mask)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
