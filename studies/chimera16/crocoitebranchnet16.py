"""Joint law over all 1,024 patterns of deaths by two seconds.
Hard constraints use only pre-hit live status and the damage report.
An Ising model adds all 45 pairwise terms to shared unary scores.
No casualty outcome enters held inference.
"""

import time

import numpy as np
from crocoiteonsetloss16 import ROOT, at, development, enrich, g, sample, targets, tensor, torch

F = torch.nn.functional
FILE = ROOT / "crocoitebranchnet-joint-local.npz"
BITS = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype("f")
A, B = np.triu_indices(10, 1)
MARGIN = BITS[:, 5:].sum(1) - BITS[:, :5].sum(1)
STEPS = 300
BATCH = 40


def summary():
    t, c = BITS[:, :5].sum(1), BITS[:, 5:].sum(1)
    return np.c_[
        BITS,
        np.eye(11)[5 + MARGIN.astype(int)],
        (t > 0) & (c > 0),
        t + c == 0,
        t + c == 1,
        t + c >= 2,
        BITS[:, A] * BITS[:, B],
    ].astype("f")


class Joint(torch.nn.Module):
    def __init__(self, n, d, b, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.35 / a**0.5))

        self.node = layer(d, 32)
        self.sender = layer(d, 24)
        self.receiver = layer(d, 24)
        self.edge = layer(b, 24)
        self.mix = layer(80, 32)
        self.head = layer(32, 1)
        self.rel = layer(24, 1)
        self.eye = tensor(np.eye(10, dtype=bool))
        self.proj = tensor(np.c_[BITS, BITS[:, A] * BITS[:, B]].T.copy())
        self.a = tensor(A)
        self.b = tensor(B)
        self.same = tensor(((A // 5) == (B // 5)).astype("f"))
        self.globalpair = torch.nn.Parameter(torch.zeros(n, 1, 2, device="cuda"))

    def forward(self, x, e):
        n, t = x.shape[:2]
        live = x[:, :, :, 0] > 0
        fixed = x[:, :, :, -1] > 0
        state = x.flatten(1, 2)
        sender = (state @ self.sender).reshape(n, t, 1, 10, 24)
        dest = (state @ self.receiver).reshape(n, t, 10, 1, 24)
        edge = (e.flatten(1, 3) @ self.edge).reshape(n, t, 10, 10, 24)
        msg = F.silu(edge + sender + dest)
        valid = live.unsqueeze(2) & ~self.eye
        msg = msg * valid.unsqueeze(-1)
        pool = torch.cat([msg.amax(3), msg.sum(3) / 4], 3).flatten(1, 2)
        h = F.silu(torch.cat([state @ self.node, pool], 2) @ self.mix)
        unary = (F.dropout(h, 0.12, self.training) @ self.head).reshape(n, t, 10) - 2
        unary = unary.masked_fill(~live, -90).masked_fill(fixed, 90)
        pair = (msg.flatten(1, 3) @ self.rel).reshape(n, t, 10, 10)
        coef = (pair[:, :, self.a, self.b] + pair[:, :, self.b, self.a]) * 0.5
        if self.mode == "constant":
            coef = self.globalpair[:, :, 0, None] * self.same + self.globalpair[:, :, 1, None] * (1 - self.same)
        if self.mode == "independent":
            coef = coef * 0
        variable = live & ~fixed
        coef = coef * (variable[:, :, self.a] & variable[:, :, self.b])
        return torch.cat([unary, coef], 2) @ self.proj


def fit(x, e, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Joint(len(tr), x.shape[-1], e.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = net(x[ix], e[ix])
        loss = -logits.log_softmax(2).gather(2, y[ix].unsqueeze(2)).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= 150:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS - 150))
        result = np.zeros((len(y), 1024), "f")
        for block in range(0, te.sum(1).max(), 128):
            indexes = [np.flatnonzero(h)[block : block + 128] for h in te]
            ids = tensor(np.stack([np.resize(j, 128) for j in indexes]))
            out = net(x[ids], e[ids]).softmax(2).cpu().numpy()
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = enrich(z)
    dead = targets(z)[0][:, :, 3]
    code = dead.astype(np.int64) @ (1 << np.arange(10))
    q = np.arange(len(code))
    j = z["j"]
    lethal = z["dmg"] >= at(z, -1)[q, j, 5]
    assert dead[q, j][lethal].all() and not dead[~z["live"]].any()
    y = tensor(code)
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("independent", "joint", "constant", "mute", "blind", "hidden"):
            if split != "strict" and mode not in ("independent", "joint", "constant"):
                continue
            x, e = make(mode)
            if mode == "blind":
                e[:, :, :, 7:] = 0
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (221, 222)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-5)
            save[split + "_" + mode] = p
            print(split, mode, round(time.monotonic() - start, 2), -np.log(p[q, code].clip(1e-12)).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
