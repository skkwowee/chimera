"""Optimize short-term team health error through individual rival hazards.
Use the same samples and initialization for all loss variants."""

import numpy as np
from crocoiteeuclasechainnet16 import GRID, ROOT, F, development, g, sample, torch, transform
from crocoitephenakitescore16 import STATE

FILE = ROOT / "crocoiteeuclasechainjoint-local.npz"


def train(x, y, mask, hp, win, tr, te, mode, seed=7731):
    torch.manual_seed(seed)
    n = len(tr)
    d = x.shape[-1] + 1
    m = y.shape[-1]

    def gpu(v):
        return torch.as_tensor(v, device="cuda")

    def layer(left, right):
        return torch.nn.Parameter(torch.randn(n, left, right, device="cuda") / left**0.5)

    params = [layer(d, 24), layer(24, m), layer(d, m)]
    opt = torch.optim.AdamW(params, lr=0.012, weight_decay=0.6, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    rng = np.random.default_rng(seed)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(h), (280, 20)) for h in tr]))
    prior = (
        gpu(np.stack([y[h].sum((0, 1)) / (hp[h] != 0).sum() for h in tr])[:, None, None, None])
        .clamp(0.0001, 0.9999)
        .logit()
        - 1.4
    )
    x, y, mask, hp, win = map(gpu, (x, y, mask, hp, win))

    def run(ix, weights, training):
        a, b, c = weights
        z = x[ix].flatten(1, 3)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        scores = (F.dropout(F.silu(z @ a), 0.25, training) @ b + z @ c).view(n, -1, 10, 5, m)
        total = (F.softplus(scores + prior) * mask[ix].unsqueeze(4)).sum(3)
        return total + torch.log((-torch.expm1(-total)).clamp_min(1e-10))

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        lab = y[ix]
        loss = F.binary_cross_entropy_with_logits(logits, lab, reduction="sum") / 180
        move = -(logits[:, :, :, 0].sigmoid() * hp[ix]).sum(2)
        delta = -(lab[:, :, :, 0] * hp[ix]).sum(2)
        if mode in ("team", "both", "strong"):
            loss = loss + (10 if mode == "strong" else 2) * (delta - move).square().mean()
        if mode in ("win", "both"):
            loss = loss + F.binary_cross_entropy_with_logits(hp[ix].sum(2) + move, win[ix])
        loss.backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():
        out = np.zeros_like(y.cpu().numpy()[:, :, :3])
        ids = np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te])
        pred = np.concatenate(
            [
                run(gpu(piece), avg, False).sigmoid()[:, :, :, :3].cpu().numpy()
                for piece in np.array_split(ids, 1 + ids.shape[1] // 32, axis=1)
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
    out = {}
    with np.load(GRID) as a, np.load(STATE) as b:
        t, u = a["t"], a["u"]
        ix = np.unique(t, return_index=True)[1]
        q, j = a["q"][ix], a["j"][ix]
        i = a["s"][q]
        np.testing.assert_array_equal(a["s"], b["s"])
        hp = (b["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        win = b["y"][q].astype("f")
        x = np.zeros((len(q), 10, 5, 86), "f")
        mask = np.zeros(x.shape[:3], bool)
        y = np.zeros((len(q), 10, 10), "f")
        x[t, u] = transform(a, "full")
        mask[t, u] = a["live"]
        y[t, u] = a["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        np.testing.assert_array_equal(mask.any(2), hp != 0)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "team", "strong", "win", "both"):
            out[split + "_" + mode] = train(x, y, mask, hp, win, tr[:, i], te[:, i], mode)[t, u]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
