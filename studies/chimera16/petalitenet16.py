"""Petalite. Predict the attacker, first-hit time, reply and survival.

Fit competing hazards over five possible gun attackers in four time
windows per player. Follow each hit with probabilities of help and
survival given help. Model lethal first hit and trade separately.
Direct heads share all encoder weights. Scores sum over victims who
have another teammate at the read. Primary strict first late unassisted
hit Brier vs direct. Development spectator features and projections.
"""

import time

import numpy as np
from iolitenet16 import SEEDS, SPLIT, F, fit, load, prepare, tensor, torch
from petalitebank16 import BINS, FILE, OUT
from sugilitenet16 import add

MAIN = ("race", "still", "alone")
TEST = ("flat", "silent", "rotate", "inactive", "veil", "direct", "short", "basic")


def path(s, k):
    return OUT / f"petalitenet-{s}-{k}-local.npz"


def inputs(z, b, k):
    u = b["u"]
    x, e = prepare(z, k if k in ("still", "silent", "rotate", "inactive", "veil", "alone") else "squad")
    n = len(u)
    row = np.arange(n)[:, None]
    side = z["order"][u, ::5] // 5
    actor = x[u].cpu().numpy()[row, side]
    edge = e[u].cpu().numpy()[row, side]
    slot = z["order"][u]
    route = z["main"][u][row, slot]
    alt = z["alt"][u][row, slot]
    it = z["items"][u][row, slot]
    time = z["time"][u, None]

    def vec(a):
        d = a[:, :, 3]
        return np.stack(
            np.broadcast_arrays(np.exp(-d / 700), d < 600, (a[:, :, 1] - d).clip(-160, 160) / 160, time / 100), 2
        )

    extra = np.concatenate([vec(route), vec(alt), it], 2) * b["live"][..., None]
    if k == "basic":
        extra *= 0
    extra = extra.reshape(n, 2, 5, -1)
    a = np.concatenate([actor, extra], 3)
    opponent = np.broadcast_to(extra[:, ::-1, None], (*edge.shape[:-1], extra.shape[-1]))
    v = np.concatenate([edge[..., :-1], opponent, edge[..., -1:]], 4)
    return tensor(a.astype("f")), tensor(v.astype("f"))


class Pair(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, size=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (size / i**0.5))

        self.player = weight(da, 32)
        self.edge = weight(de - 1, 32)
        self.out = weight(32, 28, 0.45)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 28, device="cuda"))
        self.offset = tensor(
            np.array(
                [-4.1, -4.2, -3.0, -3.0]
                + [-2.0] * 4
                + [-0.4] * 4
                + [-1.0] * 4
                + [-2.0] * 4
                + [-2.6, -4.5, -2.8, -3.0, -3.2, -5.5, -4.0, -6.0],
                "f",
            )
        )

    def embed(self, x, e):
        n, b = x.shape[:2]
        actor = (x.reshape(n, b * 10, -1) @ self.player).reshape(n, b * 10, 1, 32)
        edge = (e[..., :-1].reshape(n, b * 50, -1) @ self.edge).reshape(n, b * 10, 5, 32)
        return F.silu(actor + edge).reshape(n, b, 2, 5, 5, 32)

    def forward(self, x, e):
        n, b = x.shape[:2]
        h = F.dropout(self.embed(x, e), 0.15, self.training).reshape(n, b * 50, 32)
        out = h @ self.out + self.bias + self.offset
        return out.reshape(n, b, 2, 5, 5, 28).masked_fill(e[..., -1:] <= 0, -1e4)


def target(b):
    n = len(b["u"])
    i = b["shooter"]
    link = (i[..., None] % 5 == np.arange(5)) & (i[..., None] < 10)
    label = b["y"][:, :, None, :] & link[..., None]
    bucket = np.searchsorted(BINS, b["lag"])[..., None] == np.arange(4)
    tasks = np.concatenate([label[..., j, None] & bucket[:, :, None] for j in [0, 1, 5, 6, 7]] + [label], -1)
    return tasks.reshape(n, 2, 5, 5, 28)


def objective(q, y, _):
    event, helped, alive, dead, trade = y[..., :20].split(4, -1)
    t = q[..., :4]
    if Pair.kind == "flat":
        clock = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        hit = event.sum(4)
        clock = (F.pad(t, (0, 0, 0, 1)).logsumexp(4) * (1 - hit.cumsum(-1) + hit)).sum(-1)
    race = clock - (event * t).sum((4, 5))
    eligible = torch.cat([event, helped, event, dead], -1)
    out = q[..., 4:20]
    answer = (F.softplus(out) * eligible - out * y[..., 4:20]).sum((4, 5))
    raw = q[..., 20:]
    direct = (F.pad(raw, (0, 0, 0, 1)).logsumexp(4) - (raw * y[..., 20:]).sum(4)).sum(-1)
    return (0.35 * direct + (0 if Pair.kind == "direct" else race + answer)).mean((1, 2, 3)).sum()


def decode(q):
    t = q[..., :4]
    if Pair.kind == "flat":
        hit = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :20].reshape_as(t)
    else:
        p = F.pad(t, (0, 0, 0, 1)).softmax(4)
        hit = p[..., :5, :] * F.pad(p[..., 5:, :3].cumprod(-1), (1, 0), value=1.0)
    helped = hit * q[..., 4:8].sigmoid()
    alone = hit - helped
    alive = helped * q[..., 8:12].sigmoid()
    dead = hit * q[..., 12:16].sigmoid()
    trade = dead * q[..., 16:20].sigmoid()
    branches = torch.stack(
        [
            hit.sum(-1),
            helped.sum(-1),
            alone.sum(-1),
            hit[..., 2:].sum(-1),
            alone[..., 2:].sum(-1),
            alive.sum(-1),
            dead.sum(-1),
            trade.sum(-1),
        ],
        -1,
    )
    direct = F.pad(q[..., 20:], (0, 0, 0, 1)).softmax(4)[..., :5, :]
    return torch.cat([branches.sum(4), direct.sum(4), branches[..., 0], branches[..., 1]], -1).flatten(2, 3)


def output(b, s, k, q):
    np.testing.assert_allclose(q[..., 0], q[..., 16:21].sum(2), atol=1.0e-6)
    assert (q[..., 1] <= q[..., 0] + 1e-6).all()
    assert not (q * (~b["live"])[..., None]).any()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


def run(model, goal, loss, forecast, main, test, design, save, short=False):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    with np.load(FILE) as f:
        b = dict(f)
    u = b["u"]
    y = tensor(goal(b).astype("f"))
    for k in main + test:
        model.kind = k
        args = (*design(z, b, k), y)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            length = "short" if short or k == "short" else "long"
            q = torch.stack([fit(args, z[s][..., u], length, seed, model, loss, forecast) for seed in SEEDS]).mean(0)
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
            save(b, s, k, q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Pair, target, objective, decode, MAIN, TEST, inputs, output)
