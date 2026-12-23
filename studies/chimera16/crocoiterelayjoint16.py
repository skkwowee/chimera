"""Forecast which ally lands the first hit, when, and how the duel
resolves. Joint softmax or two separate heads on identical inputs.
Include all 5x41 states, including a trade without firearm support.
"""

import numpy as np
from crocoitepulsenet16 import design
from crocoitepulsepath16 import outcomes
from crocoiterelaynet16 import ROOT, F, development, eligible, g, inputs, sample, tensor, torch, truth

FILE = ROOT / "crocoiterelayjoint-branch-local.npz"
STEPS = 240
BATCH = 48


def world(z):
    make = design(z)

    def get(mode):
        x, e = make(mode)
        roles = x[:, :, 22:24].transpose(1, 2)
        actor = roles @ x
        pair = roles.unsqueeze(-1) @ roles.flip(1).unsqueeze(-2)
        duel = (pair.unsqueeze(-1) * e[:, :, :, :10].unsqueeze(1)).sum((2, 3))
        # All-player exposure, by role and by team.
        contact = e[:, :, :, 6] * x[:, :, 0, None] * x[:, None, :, 0]
        if mode == "duel":
            contact = contact * 0
        pressure = torch.stack([contact.amax(1), contact.amax(2)], 2)
        direct = roles @ pressure
        groups = torch.cat([pressure[:, :5].sum(1), pressure[:, 5:].sum(1)], 1)
        return torch.cat([actor.flatten(1), duel.flatten(1), direct.flatten(1), groups], 1)

    return get


class Joint(torch.nn.Module):
    def __init__(self, n, d, c, mode):
        super().__init__()
        self.mode = mode

        def param(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.3 / a**0.5))

        self.base = param(d, 24)
        self.context = param(c, 32)
        self.mix = param(56, 24)
        self.duel = param(56, 5)
        self.first = param(24, 4)
        self.pair = param(24, 20)

    def forward(self, x, c):
        n, t = x.shape[:2]
        ok = x[:, :, :, -1] > 0
        h = F.silu(x.flatten(1, 2) @ self.base).reshape(n, t, 10, 24)
        ctx = F.silu(c @ self.context)
        du = F.dropout(torch.cat([ctx, h.sum(2)], 2), 0.12, self.training) @ self.duel
        mix = torch.cat([h, ctx.unsqueeze(2).expand(-1, -1, 10, -1)], 3)
        hidden = F.dropout(F.silu(mix.flatten(1, 2) @ self.mix), 0.12, self.training)
        score = (hidden @ self.first).reshape(n, t, 10, 4) - 3
        score = score.masked_fill(~ok.unsqueeze(-1), -90).flatten(2, 3)
        cross = (hidden @ self.pair).reshape(n, t, 40, 5)
        if self.mode == "separate":
            cross = cross * 0
        return torch.cat([du.unsqueeze(2), du.unsqueeze(2) + score.unsqueeze(-1) + cross], 2).flatten(2, 3)


def target(z):
    _, _, first, _ = truth(z)
    state = outcomes(z) % 5
    who = first.reshape(len(first), 40)
    return np.c_[1 - who.sum(1), who][:, :, None] * np.eye(5)[state][:, None, :]


def fit(x, c, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Joint(len(tr), x.shape[-1], c.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.55, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(f), (STEPS, BATCH)) for f in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        a = net(x[ix], c[ix]).log_softmax(2)
        loss = -(a * y[ix]).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= 120:
            with torch.no_grad():
                for u, v in zip(avg, net.parameters(), strict=True):
                    u.add_(v)
    net.eval()
    with torch.no_grad():
        for u, v in zip(avg, net.parameters(), strict=True):
            v.copy_(u / 120)
        out = np.zeros(tuple(y.shape), "f")
        for start in range(0, te.sum(1).max(), 96):
            ix = [np.flatnonzero(f)[start : start + 96] for f in te]
            ids = tensor(np.stack([np.resize(j, 96) for j in ix]))
            p = net(x[ids], c[ids]).softmax(2).cpu().numpy()
            for j, h in enumerate(ix):
                out[h] = p[j, : len(h)]
        return out.reshape(len(y), 41, 5)


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    make = inputs(z)
    get = world(z)
    y = tensor(target(z).astype("f")).flatten(1)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("full", "separate", "duel", "sequence", "stale", "wrong", "mute", "still"):
            if split != "strict" and mode not in ("full", "separate", "sequence", "duel"):
                continue
            x = make(mode)
            c = get("silent" if mode == "mute" else "full" if mode == "wrong" else mode)
            p = np.mean([fit(x, c, y, tr, te, seed, mode) for seed in (91, 92, 93)], 0)
            np.testing.assert_allclose(p.sum((1, 2)), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p.sum(1).mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
