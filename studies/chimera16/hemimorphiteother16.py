"""Hemimorphite. Does learning dependence between deaths help?

Forecast one further loss on either side beyond the wounded pair.
Model the two binary indicators given four possible pair outcomes.
Shared team encoder, symmetric interaction for the both-lost quadrant,
impossible deaths masked at every step. Conditional on the duel flags
only in training. Enumerate all four scenarios per held case. Compare
a direct four-way forecast without the scenario information and a
product of binary forecasts. No pair or tactical outcomes fed into
the encoder. Overlapping development clocks only. Primary contrast
is the full 16-state Brier at +16, using fixed pair probabilities,
against the same architecture without the duel outcome interaction.
"""

import time
from hashlib import sha256

import numpy as np
from hemimorphitebank16 import OUT, read
from hemimorphitefire16 import SEEDS, development, fit, groups, tensor, torch
from torch.nn import functional as F

FILE = OUT / "hemimorphiteother-loss-local.npz"
MAIN = ("linked", "free", "product", "prior")
TEST = ("wrong", "ago", "noeye", "frozen", "passive", "static", "add")


def inputs(z, k):
    n = len(z["r"])
    flags = np.broadcast_to(np.arange(2)[None, :, None], (n, 2, 1))
    side = np.broadcast_to((z["j"] < 5)[:, None, None], flags.shape)
    age = np.broadcast_to(z["age"][:, None, None], flags.shape)
    risk = z["size"] > 1
    now = z[k if k in ("wrong", "ago", "noeye") else "now"]
    if k == "frozen":
        now = now[z["idx"]]
    if k == "static":
        now = 0 * now
    if k == "prior":
        now = z["full"]
    if k == "passive":
        now = now.copy()
        now[..., 11:] = 0
    static = z["static"]
    if k == "add":
        now = np.concatenate([now, z["full"]], -1)
    x = np.concatenate([static, now, flags, side, age, risk[..., None]], -1)
    return tensor(x.astype("f")), tensor(risk[..., None].astype("f"))


class Loss(torch.nn.Module):
    def __init__(self, n, dx, de):
        super().__init__()

        def w(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.own = w(dx, 16)
        self.rival = w(dx, 16, 0.35)
        self.out = w(16, 5, 0.27)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 1, 5, device="cuda"))
        self.allow = tensor(np.array([[[0, 1, 0, 1], [0, 0, 1, 1]]], "f"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        live = e[..., 0] > 0
        a = x.reshape(n, b * 2, -1)
        h = a @ self.own + (a @ self.rival).reshape(n, b, 2, 16).flip(2).reshape(n, b * 2, 16)
        q = (F.dropout(F.silu(h), 0.28, self.training) @ self.out).reshape(n, b, 2, 5) + self.bias
        base = q[..., 0:1] - 2.2
        # Whether our own duelist, the opposing one, or both die.
        more = q[..., 1:2] * self.allow + q[..., 2:3] * self.allow.flip(1)
        more += q[..., 3:4] * (self.allow * self.allow.flip(1))
        marg = base + 0.45 * more * (Loss.kind not in ("free", "product"))
        first, second = marg.unbind(2)
        third = first + second + 0.45 * q[..., 4].mean(2, keepdim=True) * (Loss.kind != "product")
        logits = torch.stack([torch.zeros_like(first), first, second, third], -1)
        ok = torch.stack([torch.ones_like(live[..., 0]), live[..., 0], live[..., 1], live.all(2)], -1)
        return logits.masked_fill(~ok.unsqueeze(-2), -1.0e4)


def objective(q, y, _):
    return (-(q.log_softmax(-1) * y).sum((2, 3))).mean(1).sum()


def decode(q):
    return q.softmax(-1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    code = np.array([1, 2])
    c = (z["pair"] <= 128) @ code
    a = z["lost"] @ code
    label = np.eye(16)[4 * c + a].reshape(-1, 4, 4)
    y = tensor(label.astype("f"))
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {a: z[a] for a in ["r", "tick", "age", "idx"]}
    for k in MAIN + TEST:
        args = (*inputs(z, k), y)
        Loss.kind = k
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            assert not (cv[0] & cv[1]).any() and (cv[1].sum(0) == 1).all()
            start = time.monotonic()
            q = (
                torch.stack([fit(args, cv, "long", seed, Loss, objective, decode) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0
            np.testing.assert_allclose(q.sum(-1), 1, atol=1e-6)
            for j in range(2):
                assert not q[z["size"][:, j] == 1, :][:, :, [1 + j, 3]].any()
            if k in ("free", "product"):
                assert not np.diff(q, axis=1).any()
            digest.update(q.tobytes())
            cost = ((q[np.arange(len(c)), c] - label.sum(1)) ** 2).sum(1)
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                [round(float(cost[z["age"] == a].mean()), 6) for a in [0, 8, 16]],
                flush=True,
            )
            save[s + "_" + k] = np.rint(q * 65535).astype("u2")
    np.savez_compressed(FILE, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
