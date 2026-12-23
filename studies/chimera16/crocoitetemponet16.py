"""Three clocks for a reported duel. At +16 predict whether and when
the shooter finishes this victim, then assign one of ten trading slots
or none, optionally conditioned on that finish interval. No observed
future time enters the held estimates.
"""

import numpy as np
from crocoitepulsenet16 import timing
from crocoiterelaychain16 import ROOT, F, development, eligible, g, inputs, sample, targets, tensor, torch, world

FILE = ROOT / "crocoitetemponet-finish-local.npz"
STEPS = 260
BATCH = 64


def labels(z):
    y = targets(z)
    clock = timing(z)[1][eligible(z)]
    assert (clock[y[:, 0] == 0] <= 128).all()
    interval = np.eye(3)[np.searchsorted([32, 64], clock)]
    return np.c_[y[:, 0], (interval[:, :, None] * y[:, None, 1:]).reshape(len(y), 33)].astype("f")


class Clock(torch.nn.Module):
    def __init__(self, n, d, c, mode):
        super().__init__()
        self.mode = mode

        def param(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.25 / a**0.5))

        self.actor = param(d, 28)
        self.context = param(c, 28)
        self.finish = param(56, 4)
        self.mix = param(56, 24)
        self.head = param(24, 4)

    def forward(self, x, c):
        n, t = x.shape[:2]
        ok = x[:, :, :, -1] > 0
        h = F.silu(x.flatten(1, 2) @ self.actor).reshape(n, t, 10, 28)
        ctx = F.silu(c @ self.context)
        clock = F.dropout(torch.cat([ctx, h.sum(2)], 2), 0.15, self.training) @ self.finish
        mix = torch.cat([h, ctx.unsqueeze(2).expand(-1, -1, 10, -1)], 3)
        unit = F.dropout(F.silu(mix.flatten(1, 2) @ self.mix), 0.15, self.training)
        raw = (unit @ self.head).reshape(n, t, 10, 4)
        delta = raw[:, :, :, 1:]
        if self.mode == "shared":
            delta = delta * 0
        score = raw[:, :, :, :1] + delta - 3
        follow = F.pad(score.masked_fill(~ok.unsqueeze(-1), -90).transpose(2, 3), (1, 0))
        if self.mode == "flat":
            return torch.cat([clock[:, :, :1], (clock[:, :, 1:, None] + follow).flatten(2, 3)], 2).log_softmax(2)
        clock = clock.log_softmax(2)
        return torch.cat([clock[:, :, :1], (clock[:, :, 1:, None] + follow.log_softmax(3)).flatten(2, 3)], 2)


def fit(x, c, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Clock(len(tr), x.shape[-1], c.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.55, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(f), (STEPS, BATCH)) for f in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = -(net(x[ix], c[ix]) * y[ix]).sum() / BATCH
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
        for start in range(0, te.sum(1).max(), 128):
            ix = [np.flatnonzero(f)[start : start + 128] for f in te]
            ids = tensor(np.stack([np.resize(j, 128) for j in ix]))
            p = net(x[ids], c[ids]).exp().cpu().numpy()
            for j, h in enumerate(ix):
                out[h] = p[j, : len(h)]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    make = inputs(z)
    get = world(z)
    y = tensor(labels(z))
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("clock", "shared", "flat", "snapshot", "stale", "wrong", "silent", "duel"):
            if split != "strict" and mode not in ("clock", "shared", "flat", "snapshot"):
                continue
            x = make(mode if mode in ("snapshot", "stale", "wrong") else "sequence")
            c = get("full" if mode == "wrong" else mode)
            p = np.mean([fit(x, c, y, tr, te, seed, mode) for seed in (101, 102, 103)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
