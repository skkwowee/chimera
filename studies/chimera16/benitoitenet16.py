"""Benitoite. First damage and surviving conversion in both directions.

Development only. At the half-second pause score the first damaging
directed edge among 20 or null. Then predict whether the same shooter
kills the same victim by three seconds, survives or is traded. Compare
to six independent categorical predictions from the same representation.
Primary is clean conversion versus direct, strict, all decisions. Test
matched projection alternatives, report and motion controls. The alone
head only allows damage from a rival before either candidate fires.
"""

import time

import numpy as np
from anatasenet16 import OUT, SEEDS, SPLIT, F, fit, load, tensor, torch
from anatasenet16 import design as core
from benitoitebank16 import RESULT
from brookitepaths16 import PROBE
from brookitepaths16 import design as probes

MAIN = ("forward", "fan")
TEST = ("still", "reverse", "swap", "veil", "nohelp", "silent", "wrong", "restricted", "chain", "direct", "long")


def path(s, k):
    return OUT / f"benitoitenet-{s}-{k}-local.npz"


def data():
    z = load()
    for src, key, name in [(PROBE, "probe", "probe"), (RESULT, "y", "outcome")]:
        with np.load(src) as f:
            for c in ("r", "tick"):
                np.testing.assert_array_equal(f[c], z[c])
            z[name] = f[key]
    return z


def design(z, k):
    return probes(z, "fan") if k == "fan" else core(z, k)


class Contact(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.edge = weight(de - 1, 32)
        self.actor = weight(da, 32)
        self.link = weight(32, 32, 0.6)
        self.peer = weight(32, 32, 0.3)
        self.rival = weight(32, 24, 0.28)
        self.unit = weight(32, 24, 0.22)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 2, 12, device="cuda"))
        self.shift = tensor(np.array([-4.9, 0.5, 1.7, 1.0, -0.9, 0.4, -4.9, -5.4, -5.6, -7.5, -6, -5.8], "f"))
        self.forbid = tensor((np.arange(2)[:, None] == 0) & (np.arange(12) % 6 == 5))

    def forward(self, x, e):
        n, b = x.shape[:2]
        live = e[..., -1:] > 0
        h = F.silu(e[..., :-1].reshape(n, b * 10, -1) @ self.edge)
        h = F.dropout(h, 0.1, self.training)
        allies = h.reshape(n, b, 2, 5, 32).masked_fill(~live, -1e4).amax(3)
        state = F.silu(x.flatten(1, 2) @ self.actor + allies.flatten(1, 2) @ self.link)
        state = state + (state @ self.peer).reshape(n, b, 2, 32).flip(2).flatten(1, 2)
        state = F.dropout(state, 0.2, self.training)
        u = (state @ self.unit).reshape(n, b, 2, 1, 2, 12)
        v = (h @ self.rival).reshape(n, b, 2, 5, 2, 12)
        p = (u + v + self.bias + self.shift).masked_fill(~live[..., None] | self.forbid, -1e4)
        return p.reshape(n, b, 20, 12)


def classify(p):
    return F.pad(torch.cat([p[..., 0:1], p[..., 6:]], -1), (0, 0, 0, 1))


def loss(p, y, k):
    y = y.reshape(*p.shape[:3], 6)
    logits = classify(p)
    ce = logits.logsumexp(2) - (logits[:, :, :20] * torch.cat([y[..., :1], y], -1)).sum(2)
    hit, kill, clean = y[..., :3].unbind(-1)
    risk = torch.stack([hit, kill, kill - clean, hit, hit], -1)
    branch = (F.softplus(p[..., 1:6]) * risk - y[..., 1:] * p[..., 1:6]).sum((2, 3))
    chain = ce[..., 0] + branch
    flat = ce[..., 1:].sum(-1)
    return ((0 if k == "direct" else chain) + (0 if k == "chain" else 0.4 * flat)).mean(1).sum()


def forecast(p):
    q = classify(p).softmax(2)[:, :, :20]
    h = q[..., 0]
    k, s, r, w, a = p[..., 1:6].sigmoid().unbind(-1)
    kill = h * k
    tree = torch.stack([h, kill, kill * s, kill * (1 - s) * r, h * w, h * a], -1)
    return torch.cat([tree, q[..., 1:]], -1).reshape(*p.shape[:2], 2, 5, 2, 12)


def run(z, s, k, args):
    start = time.monotonic()
    q = torch.stack([fit(args, z[s], k, seed, Contact, loss, forecast) for seed in SEEDS]).mean(0).cpu().numpy()
    assert q.shape == (len(z["r"]), 2, 5, 2, 12)
    assert np.isfinite(q).all() and q.min() >= 0 and q.sum((1, 2, 3)).max() < 1.00001
    assert (q[..., 2] + q[..., 3] <= q[..., 1] + 1e-6).all() and (q[..., 1] <= q[..., 0] + 1e-6).all()
    assert not q[:, :, :, 0, 5].any() and not q[:, :, :, 0, 11].any()
    assert not (q * (z["pos"][:, None, 2, 5:, 5, None, None] <= 0)).any()
    print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)
    return q


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
    y = tensor(z["outcome"])
    for s in SPLIT:
        for k in MAIN + (TEST if s == "strict" else ()):
            q = run(z, s, k, (*design(z, k), y))
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)


if __name__ == "__main__":
    main()
