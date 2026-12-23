"""Compare direct round learning to margin supervision on identical
current inputs. Pool all T-CT edges and include resources explicitly.
Conditional win logits increase with the predicted CT minus T losses.
A shuffled auxiliary uses within-fold batch shifts during fitting.
Only forecast margins enter held conditional values.
"""

import time

import numpy as np
from crocoiteaidnet16 import ROOT, design, development, g, sample, tensor, torch
from crocoiteaidscore16 import base, truth

F = torch.nn.functional
FILE = ROOT / "crocoiteaidjoint-shared-local.npz"
STEPS = 300
BATCH = 64


class Net(torch.nn.Module):
    def __init__(self, n, d, c):
        super().__init__()

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.1 / a**0.5))

        self.edge = layer(d, 24)
        self.hidden = layer(48 + c, 24)
        self.head = layer(24, 13)
        self.skip = layer(c, 13)
        self.slope = torch.nn.Parameter(torch.zeros(n, 1, 1, device="cuda"))

    def forward(self, x, core):
        mask = x[:, :, :, 0:1] > 0
        edge = F.silu(x.flatten(1, 2) @ self.edge).reshape(*x.shape[:3], 24)
        pool = torch.cat([(edge * mask).sum(2) / mask.sum(2).clamp_min(1), edge.amax(2), core], 2)
        h = F.dropout(F.silu(pool @ self.hidden), 0.25, self.training)
        y = h @ self.head + core @ self.skip
        return y[:, :, 0], y[:, :, 1:2], y[:, :, 2:13], F.softplus(self.slope)


def fit(x, c, y, delta, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1], c.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        direct, intercept, margin, slope = net(x[ix], c[ix])
        label = y[ix]
        shift = delta[ix]
        if mode == "shuffle":
            shift = shift.roll(1, 1)
        loss = F.binary_cross_entropy_with_logits(direct, label, reduction="sum")
        if mode != "direct":
            loss = loss - 0.6 * margin.log_softmax(2).gather(2, (5 + shift).unsqueeze(-1)).sum()
            cond = (intercept + slope * shift.unsqueeze(-1)).squeeze(-1)
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(cond, label, reduction="sum")
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        result = np.zeros((len(y), 13))
        for block in range(0, te.sum(1).max(), 256):
            indexes = [np.flatnonzero(h)[block : block + 256] for h in te]
            ids = tensor(np.stack([np.resize(j, 256) for j in indexes]))
            direct, intercept, margin, slope = net(x[ids], c[ids])
            p = margin.softmax(2)
            value = (p * (intercept + slope * torch.arange(-5, 6, device="cuda")).sigmoid()).sum(2)
            out = torch.cat([direct.sigmoid().unsqueeze(-1), value.unsqueeze(-1), p], 2).cpu().numpy()
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    x = design(z)
    y = tensor(d.win.to_numpy()[z["r"]].astype("f"))
    delta = tensor(truth(z)[1].astype(np.int64))
    core = base(z)
    # Fixed units only. No scaling estimated from test observations.
    scales = np.array([1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 1, 1])
    c = tensor(np.c_[np.ones(len(core)), core / scales].astype("f"))
    save = {name: z[name] for name in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("direct", "joint", "shuffle", "plain"):
            if mode == "shuffle" and split != "strict":
                continue
            v = x("plain" if mode == "plain" else "full")
            p = np.mean([fit(v, c, y, delta, tr, te, seed, mode) for seed in (456, 457, 458)], 0)
            np.testing.assert_allclose(p[:, 2:].sum(1), 1, atol=2e-6)
            save[split + "_" + mode] = p
            print(
                split,
                mode,
                round(time.monotonic() - start, 2),
                ((p[:, :2] - y.cpu().numpy()[:, None]) ** 2).mean(0),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
