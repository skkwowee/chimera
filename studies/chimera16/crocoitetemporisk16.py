"""Every living player's competing damage and survival outcomes.
State 0 untouched, 1 survives damage, 2 dies +17..48, 3 dies +49..128.
Inputs end +16. Test an auxiliary damage forecast and opponent coverage.
"""

import numpy as np
from crocoitepulsenet16 import ROOT, at, design, development, eligible, events, g, sample, tensor, torch

F = torch.nn.functional
FILE = ROOT / "crocoitetemporisk-life-local.npz"
STEPS = 260
BATCH = 48


def outcomes(z):
    use = eligible(z)
    count = events(z)
    early = count("dead", 16, 48) > 0
    late = count("dead", 48, 128) > 0
    hurt = count("take", 16, 128) > 0
    state = np.where(early, 2, np.where(late, 3, hurt.astype(int)))
    live = at(z, 16)[:, :, 5] > 0
    assert not ((early | late) & ~live)[use].any()
    return state[use], live[use]


def features(z):
    make = design(z)

    def get(mode):
        x, e = make(mode)
        contact = e[:, :, :, 6]
        # All directed contacts at +16. For observer i facing j,
        # how strongly does another enemy of i already cover i?
        incoming = contact.transpose(1, 2)
        outgoing = contact

        def others(a):
            return (a.sum(2, keepdim=True) - a).clamp_min(0)

        extra = torch.stack(
            [
                others(incoming),
                others(outgoing),
                others(incoming).transpose(1, 2),
                others(outgoing).transpose(1, 2),
                incoming * others(outgoing),
                outgoing * others(incoming),
            ],
            3,
        )
        if mode != "cover":
            extra = extra * 0
        return x, torch.cat([e, extra], 3)

    return get


class Graph(torch.nn.Module):
    def __init__(self, n, d, c, mode):
        super().__init__()
        self.mode = mode

        def param(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.3 / a**0.5))

        self.actor = param(d, 32)
        self.emit = param(d, 24)
        self.read = param(d, 24)
        self.edge = param(c, 24)
        self.mix = param(80, 32)
        self.head = param(32, 4)
        self.eye = tensor(np.eye(10, dtype=bool))

    def forward(self, x, e):
        n, t = x.shape[:2]
        xf = x.flatten(1, 2)
        left = (xf @ self.read).reshape(n, t, 10, 1, 24)
        right = (xf @ self.emit).reshape(n, t, 1, 10, 24)
        pair = (e.flatten(1, 3) @ self.edge).reshape(n, t, 10, 10, 24)
        valid = (x[:, :, :, 0].unsqueeze(2) > 0) & ~self.eye
        msg = F.silu(left + right + pair) * valid.unsqueeze(-1)
        pooled = torch.cat([msg.amax(3), msg.sum(3) / 4], 3).flatten(1, 2)
        unit = F.silu(torch.cat([xf @ self.actor, pooled], 2) @ self.mix)
        v = (F.dropout(unit, 0.12, self.training) @ self.head).reshape(n, t, 10, 4)
        if self.mode == "binary":
            p = v[:, :, :, 0] - 2
            return torch.stack([F.logsigmoid(-p), F.logsigmoid(p)], 3)
        if self.mode == "factor":
            hit = v[:, :, :, 0] - 1
            branch = v[:, :, :, 1:].log_softmax(3)
            return torch.cat([F.logsigmoid(-hit).unsqueeze(3), F.logsigmoid(hit).unsqueeze(3) + branch], 3)
        return v.log_softmax(3)


def fit(x, c, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Graph(len(tr), x.shape[-1], c.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.55, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    if mode == "binary":
        y = y.reshape(*y.shape[:2], 2, 2).sum(-1)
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
    make = features(z)
    state, live = outcomes(z)
    y = tensor((np.eye(4)[state] * live[:, :, None]).astype("f"))
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("full", "binary", "factor", "cover", "stale", "wrong", "actor", "blind", "flat", "silent"):
            if split != "strict" and mode not in ("full", "binary", "cover", "factor"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (313, 314)], 0)
            np.testing.assert_allclose(p.sum(2), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p[live].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
