"""Couple the reported pair's damage and survival histories. Predict the
remaining eight players with shared unary heads. Return probabilities for
each player plus a normalized 4 x 4 table for the reported pair.
"""

import numpy as np
from crocoitetemporisk16 import ROOT, F, Graph, development, eligible, features, g, outcomes, sample, tensor, torch

FILE = ROOT / "crocoitetempopair-risk-local.npz"
STEPS = 260
BATCH = 48


class Risk(Graph):
    def __init__(self, n, d, c, mode):
        super().__init__(n, d, c, "factor")
        self.variant = mode
        self.impact = torch.nn.Parameter(torch.randn(n, 2 * d + c, 24, device="cuda") * 0.15)
        self.cross = torch.nn.Parameter(torch.zeros(n, 24, 16, device="cuda"))

    def forward(self, x, e):
        v = super().forward(x, e)
        n, t = x.shape[:2]
        role = x[:, :, :, 22:24].transpose(2, 3)
        dual = role.transpose(2, 3).sum(3)
        actors = role @ x
        pair = role[:, :, 0, :, None] * role[:, :, 1, None, :]
        edge = (e * pair.unsqueeze(-1)).sum((2, 3))
        vec = torch.cat([actors.flatten(2, 3), edge], 2)
        logits = F.silu(vec @ self.impact) @ self.cross
        shift = logits.reshape(n, t, 4, 4)
        if self.variant == "zero":
            shift = shift * 0
        if self.variant == "death":
            mask = torch.arange(4, device="cuda") >= 2
            shift = shift[:, :, :1, :1] * (mask[:, None] & mask)
        if self.variant == "add":
            shift = shift.mean(2, keepdim=True) + shift.mean(3, keepdim=True)
        duel = role @ v
        joint = duel[:, :, 0, :, None] + duel[:, :, 1, None, :] + shift
        joint = joint.flatten(2, 3).log_softmax(2)
        return torch.cat([(v * (1 - dual).unsqueeze(-1)).flatten(2, 3), joint], 2)


def fit(x, e, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Risk(len(tr), x.shape[-1], e.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.55, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(f), (STEPS, BATCH)) for f in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = -(net(x[ix], e[ix]) * y[ix]).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= 130:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / 130)
        out = np.zeros(tuple(y.shape), "f")
        for start in range(0, te.sum(1).max(), 96):
            ix = [np.flatnonzero(f)[start : start + 96] for f in te]
            ids = tensor(np.stack([np.resize(j, 96) for j in ix]))
            p = net(x[ids], e[ids]).exp().cpu().numpy()
            for j, h in enumerate(ix):
                out[h] = p[j, : len(h)]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d, z = development()[0], sample()
    use = eligible(z)
    make = features(z)
    state, live = outcomes(z)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    r = np.arange(len(state))
    i, j = save["i"], save["j"]
    labels = np.eye(4)[state] * live[:, :, None]
    duel = labels[r, i, :, None] * labels[r, j, None, :]
    labels[r, i] = 0
    labels[r, j] = 0
    y = tensor(np.c_[labels.reshape(len(r), 40), duel.reshape(len(r), 16)].astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), save["r"]):
        for mode in ("joint", "zero", "death", "add", "actor", "silent", "flat", "wrong", "stale"):
            if split != "strict" and mode not in ("joint", "zero", "death", "actor"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (313, 314)], 0)
            pair = p[:, 40:].reshape(len(r), 4, 4)
            unary = p[:, :40].reshape(len(r), 10, 4)
            unary[r, i] = pair.sum(2)
            unary[r, j] = pair.sum(1)
            np.testing.assert_allclose(unary.sum(2), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, ((pair - duel) ** 2).sum((1, 2)).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
