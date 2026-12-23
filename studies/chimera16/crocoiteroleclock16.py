"""Will a replay warning still be timely after a quarter second?
Train a joint first-death time and duel outcome distribution or a
direct binary endpoint. All inputs fixed at initial injury. A call
may be too fast even if the correct player dies.
"""

import numpy as np
from crocoiterolealert16 import timing
from crocoiterolenet16 import ROOT, at, design, development, g, sample, tensor, torch

F = torch.nn.functional
FILE = ROOT / "crocoiteroleclock-time-local.npz"
STEPS = 250
BATCH = 64


def labels(z):
    s, v = timing(z)
    # bit 0 shooter dies, bit 1 victim dies, bucket 4 neither dead.
    result = (s <= 128).astype(int) + 2 * (v <= 128)
    bucket = np.searchsorted([8, 16, 32, 128], np.minimum(s, v))
    state = np.where(result > 0, 1 + 3 * bucket + result - 1, 0)
    assert state.max() <= 12
    return state


class Race(torch.nn.Module):
    def __init__(self, n, d, b, out):
        super().__init__()

        def param(a, k):
            return torch.nn.Parameter(torch.randn(n, a, k, device="cuda") * (1.2 / a**0.5))

        self.sender = param(d, 24)
        self.dest = param(d, 24)
        self.edge = param(b, 24)
        self.mix = param(2 * (d + 3 * 24), 48)
        self.head = param(48, out)
        self.eye = tensor(np.eye(10, dtype=bool))

    def forward(self, x, e):
        n, t = x.shape[:2]
        xf = x.flatten(1, 2)
        a = (xf @ self.sender).reshape(n, t, 1, 10, 24)
        b = (xf @ self.dest).reshape(n, t, 10, 1, 24)
        c = (e.flatten(1, 3) @ self.edge).reshape(n, t, 10, 10, 24)
        valid = (x[:, :, :, 0].unsqueeze(2) > 0) & ~self.eye
        msg = F.silu(a + b + c) * valid.unsqueeze(-1)
        roles = x[:, :, :, 22:24].transpose(2, 3)
        actors = torch.cat([x, msg.amax(3), msg.sum(3) / 4], 3)
        # Include each duelist's message from their specific counterpart.
        pair = roles.unsqueeze(-1) @ roles.flip(2).unsqueeze(-2)
        direct = (pair.unsqueeze(-1) * msg.unsqueeze(2)).sum((3, 4))
        unit = torch.cat([roles @ actors, direct], 3).flatten(2, 3)
        h = F.silu(unit @ self.mix)
        return F.dropout(h, 0.16, self.training) @ self.head


def fit(x, e, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Race(len(tr), x.shape[-1], e.shape[-1], 2 if mode == "direct" else 13)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.6, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(f), (STEPS, BATCH)) for f in tr]))
    if mode == "direct":
        y = ((y == 8) | (y == 11)).long()
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = net(x[ix], e[ix])
        loss = -logits.log_softmax(2).gather(2, y[ix].unsqueeze(2)).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= 125:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS - 125))
        out = np.zeros((len(y), net.head.shape[-1]), "f")
        for start in range(0, te.sum(1).max(), 96):
            ix = [np.flatnonzero(f)[start : start + 96] for f in te]
            ids = tensor(np.stack([np.resize(j, 96) for j in ix]))
            p = net(x[ids], e[ids]).softmax(2).cpu().numpy()
            for j, h in enumerate(ix):
                out[h] = p[j, : len(h)]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    make = design(z)
    live = z["dmg"] < at(z, -1)[np.arange(len(z["r"])), z["j"], 5]
    state = labels(z)
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("track", "direct", "still", "full", "mute", "blind"):
            if split != "strict" and mode not in ("track", "direct", "full"):
                continue
            x, e = make("track" if mode == "direct" else mode)
            p = np.mean([fit(x, e, tensor(state), tr & live, te, seed, mode) for seed in (34, 35, 36)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p[live].mean(0).round(4), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
