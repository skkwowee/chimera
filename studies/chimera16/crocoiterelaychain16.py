"""Split a trade into the shooter finishing this victim and a follow-up
kill by one of the surviving allies. Compare flat softmax, conditional
training and direct assignment, using the same inputs at tick +16.
"""

import numpy as np
from crocoiterelayjoint16 import ROOT, F, development, eligible, g, inputs, sample, tensor, torch, world
from crocoiterelaynet16 import exchange, truth

FILE = ROOT / "crocoiterelaychain-trade-local.npz"
STEPS = 260
BATCH = 64


def targets(z):
    use = eligible(z)
    _, credit, _, _ = truth(z)
    finish = exchange(z)[1][use]
    assert (finish | ~credit.any(1)).all()
    # Non-finish, finish without trade, trade by slot.
    return np.c_[~finish, finish & ~credit.any(1), credit].astype("f")


class Chain(torch.nn.Module):
    def __init__(self, n, d, c, mode):
        super().__init__()
        self.mode = mode

        def param(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.25 / a**0.5))

        self.actor = param(d, 28)
        self.context = param(c, 28)
        self.finish = param(56, 1)
        self.mix = param(56, 24)
        self.head = param(24, 1)

    def forward(self, x, c):
        n, t = x.shape[:2]
        ok = x[:, :, :, -1] > 0
        h = F.silu(x.flatten(1, 2) @ self.actor).reshape(n, t, 10, 28)
        ctx = F.silu(c @ self.context)
        kill = F.dropout(torch.cat([ctx, h.sum(2)], 2), 0.15, self.training) @ self.finish
        mix = torch.cat([h, ctx.unsqueeze(2).expand(-1, -1, 10, -1)], 3)
        unit = F.dropout(F.silu(mix.flatten(1, 2) @ self.mix), 0.15, self.training)
        logit = (unit @ self.head).reshape(n, t, 10) - 3
        logit = logit.masked_fill(~ok, -90)
        follow = F.pad(logit, (1, 0)).log_softmax(2)
        if self.mode == "flat":
            return torch.cat([-kill, torch.zeros_like(kill), logit], 2).log_softmax(2)
        if self.mode == "direct":
            return follow
        return torch.cat([F.logsigmoid(-kill), F.logsigmoid(kill) + follow], 2)


def fit(x, c, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Chain(len(tr), x.shape[-1], c.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.55, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    if mode == "direct":
        y = torch.cat([y[:, :2].sum(1, keepdim=True), y[:, 2:]], 1)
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
    y = tensor(targets(z))
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("full", "direct", "flat", "snapshot", "stale", "wrong", "mute", "still", "duel", "silent"):
            if split != "strict" and mode not in ("full", "direct", "flat", "snapshot", "wrong"):
                continue
            x = make(mode if mode in ("snapshot", "stale", "wrong", "mute", "still") else "sequence")
            c = get("silent" if mode == "mute" else "full" if mode == "wrong" else mode)
            p = np.mean([fit(x, c, y, tr, te, seed, mode) for seed in (101, 102, 103)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p[:, -10:].sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
