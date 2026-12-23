"""Exact joint law of the ten subsequent death indicators, spectator only.
Dead slots are fixed to zero. Auxiliary targets are training supervision."""

import numpy as np
from crocoiteirispersonal16 import ROOT, base, degrees, development, g, sample, torch, visual
from torch.nn import functional as F

FILE = ROOT / "crocoitegarnetjoint-mask-local.npz"
I, J = np.triu_indices(10, 1)
BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype("f")
BASIS = np.c_[BITS, BITS[:, I] * BITS[:, J]]


def data(z, d):
    a, pub, own = base(z, d)
    vision, hidden = visual(z, a)
    s, q, w = a["s"], a["q"], a["w"]
    x = z["x"][s, 8]
    live = x[:, :, 5] > 0

    def pack(values):
        y = np.zeros((*live.shape, values.shape[1]), "f")
        y[q, w] = values
        return y

    features = pack(np.c_[pub, own, vision["vision"], hidden])
    y = pack(a["y"])
    dist = np.linalg.norm(x[:, I, :3] - x[:, J, :3], axis=2)
    same = np.broadcast_to(I // 5 == J // 5, dist.shape)
    look = z["view"][s, 7] & (x[:, :, 14, None] <= 0)
    aim = np.exp(-degrees(x) / 12) * look
    killer = (z["p"][s, None] == I) | (z["p"][s, None] == J)
    mutual = np.maximum(aim[:, I, J], aim[:, J, I])
    clear = look[:, I, J] | look[:, J, I]
    near = np.exp(-dist / 650)
    edges = np.stack([same, ~same, near * same, near * ~same, killer * same, killer * ~same, clear, mutual], 2).astype(
        "f"
    )
    return a, features, edges, y, live


def tensor(x):
    return torch.as_tensor(x, device="cuda")


def train(x, edges, y, live, tr, te, mode, seed=575):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    width = x.shape[2] + 1
    params = [
        layer(width, 32),
        layer(32, y.shape[2]),
        layer(width, y.shape[2]),
        torch.nn.Parameter(torch.zeros(n, edges.shape[2], 1, device="cuda")),
    ]
    avg = [torch.zeros_like(v) for v in params]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    steps = 320
    batch = 48
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (steps, batch)) for h in tr]))
    # Moments across living slots in training boards only.
    wt = tr.astype("d") / (tr @ live.sum(1))[:, None]
    mu = wt @ x.sum(1)
    sd = np.sqrt((wt @ (x**2).sum(1) - mu**2).clip(0.0001))
    bias = tensor((wt @ y.sum(1)).astype("f")).clamp(0.0001, 0.9999).logit()[:, None]
    mu, sd = [tensor(v.astype("f"))[:, None] for v in (mu, sd)]
    label = tensor((y[:, :, 0] @ (2 ** np.arange(10))).astype(int))
    basis = tensor(BASIS.T.copy())
    x, edges, y, live = map(tensor, (x, edges, y, live))

    def run(ix, weights, training):
        a, b, c, e = weights
        h = ((x[ix].flatten(1, 2) - mu) / sd).clamp(-5, 5)
        h = torch.cat([h, torch.ones_like(h[:, :, :1])], 2)
        out = F.dropout(F.silu(h @ a), 0.3, training) @ b + h @ c + bias
        out = out.reshape(n, -1, 10, 8)
        unary = out[:, :, :, 0].masked_fill(~live[ix], -100.0)
        pair = (edges[ix].flatten(1, 2) @ e).reshape(n, -1, 45) * (mode != "solo")
        logits = torch.cat([unary, pair], 2) @ basis
        return logits, out

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits, out = run(ix, params, True)
        loss = F.cross_entropy(logits.flatten(0, 1), label[ix].flatten(), reduction="sum")
        extra = F.binary_cross_entropy_with_logits(out[:, :, :, 1:], y[ix][:, :, :, 1:], reduction="none")
        loss += 0.25 * (extra * live[ix].unsqueeze(-1)).sum() * (mode != "bare")
        (loss / batch).backward()
        opt.step()
        if step >= steps // 2:
            with torch.no_grad():
                for u, v in zip(avg, params, strict=True):
                    u.add_(v / (steps // 2))
    with torch.no_grad():
        ids = np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te])
        p = np.empty((len(x), 1024), "f")
        assert np.all(te.sum(0) == 1)
        for j in range(0, ids.shape[1], 48):
            ix = ids[:, j : j + 48]
            vals = run(tensor(ix), avg, False)[0].softmax(-1).cpu().numpy()
            for i, t in enumerate(ix):
                k = min(len(t), max(0, te[i].sum() - j))
                p[t[:k]] = vals[i, :k]
        np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
        return p


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, x, edges, y, live = data(z, d)
    s = a["s"]
    bank = dict(s=s, live=live, y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("solo", "joint", "bare"):
            bank[split + "_" + mode] = train(x, edges, y, live, tr[:, s], te[:, s], mode)
            print(split, mode, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
