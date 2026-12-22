"""Lazulite. Integrate engagement time, killer survival and conversion.

One race among 50 ordered gun-kill edges in five time windows. Branch on
killer survival 96 ticks after the kill before predicting whether the
killer's side lost fewer players over the five-second clock. If that
side fails to retain, predict a reversal. Model trades given a fall and
a clean second given a delayed retained kill. Compare same-encoder direct
heads for first, retained, delayed retained and quiet retained pairs.
Primary strict first 51-class delayed retained Brier. Development only.
"""

import numpy as np
from gapfresh16 import rotate
from lazulitebank16 import BINS, FILE, OUT
from petalitenet16 import SEEDS, SPLIT, F, add, fit, inputs, load, tensor, time, torch

MAIN = ("team", "single", "still")
TEST = ("alone", "silent", "rotate", "veil", "inactive", "flat", "direct", "short", "basic", "wrong", "joint")


def path(s, k):
    return OUT / f"lazulitenet-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = inputs(z, b, k)
    # Other teammates' capacity, excluding each actor.
    n = len(x)
    force = e[..., 12:18]
    live = e[..., -1].amax(3)
    slot = torch.eye(5, device="cuda")[None, None, :, :, None]

    def others(p):
        a = p[:, :, None] * (1 - slot)
        return torch.cat([a.amax(3), a.sum(3) / 4], -1)

    pressure = force.amax(3)
    danger = force.flip(1).transpose(2, 3).amax(3)
    attrs = torch.cat([x[..., :6], live[..., None], pressure, danger], -1)
    info = others(attrs)
    if k in ("single", "alone"):
        info *= 0
    if k == "wrong":
        peer = tensor((rotate(b["live"]) % 5).reshape(n, 2, 5))
        info = info.gather(2, peer[..., None].expand_as(info))
    peer = info.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1)
    return torch.cat([x, info], -1), torch.cat([e[..., :-1], peer, e[..., -1:]], -1)


class Net(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.actor = weight(da, 32)
        self.duel = weight(de - 1, 32)
        self.read = weight(32, 39, 0.45)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 39, device="cuda"))
        self.offset = tensor(
            np.array(
                [-5.6, -5.4, -5.0, -5.2, -4.9]
                + [1.9] * 5
                + [2.9] * 5
                + [1.5] * 5
                + [-1.1] * 5
                + [-1.6] * 5
                + [0.0] * 5
                + [-3.9, -4.2, -4.7, -5.3],
                "f",
            )
        )

    def forward(self, x, e):
        n, b = x.shape[:2]
        actor = (x.reshape(n, b * 10, -1) @ self.actor).reshape(n, b * 10, 1, 32)
        duel = (e[..., :-1].reshape(n, b * 50, -1) @ self.duel).reshape(n, b * 10, 5, 32)
        h = F.silu(actor + duel).reshape(n, b * 50, 32)
        raw = F.dropout(h, 0.15, self.training) @ self.read + self.offset + self.bias
        return raw.reshape(n, b, 50, 39).masked_fill(e[..., -1:].reshape(n, b, 50, 1) <= 0, -1e4)


def target(b):
    y = b["y"]
    code = np.searchsorted(BINS, b["lag"])[:, None, None] == np.arange(5)
    p, live, trade, keep, late, quiet, loss, _ = np.moveaxis(y, -1, 0)
    branch = np.stack([p, live, trade, keep & live, keep & ~live, loss, quiet], -1)
    return np.concatenate([*(code & a[..., None] for a in np.moveaxis(branch, -1, 0)), y[..., [0, 3, 4, 5]]], -1)


def objective(q, y, _):
    t = q[..., :5]
    event, live, trade, up, down, loss, quiet = y[..., :35].split(5, -1)
    if Net.kind == "flat":
        clock = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        a = event.sum(2)
        clock = (F.pad(t, (0, 0, 0, 1)).logsumexp(2) * (1 - a.cumsum(-1) + a)).sum(-1)
    race = clock - (t * event).sum((2, 3))
    retain = up + down
    late = F.pad(retain[..., 2:], (2, 0))
    risk = torch.cat([event, event - live, live, event - live, event - retain, late], -1)
    if Net.kind == "joint":
        risk = torch.cat([event, event - live, event, event * 0, event - retain, late], -1)
        labels = torch.cat([live, trade, retain, event * 0, loss, quiet], -1)
    else:
        labels = y[..., 5:35]
    branch = (F.softplus(q[..., 5:35]) * risk - q[..., 5:35] * labels).sum((2, 3))
    raw = q[..., 35:]
    direct = (F.pad(raw, (0, 0, 0, 1)).logsumexp(2) - (raw * y[..., 35:]).sum(2)).sum(-1)
    return (0.37 * direct + (0 if Net.kind == "direct" else race + branch)).mean(1).sum()


def decode(q):
    t = q[..., :5]
    if Net.kind == "flat":
        p = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :250].reshape_as(t)
    else:
        h = F.pad(t, (0, 0, 0, 1)).softmax(2)
        p = h[..., :50, :] * F.pad(h[..., 50:, :4].cumprod(-1), (1, 0), value=1.0)
    live, back, up, down, lose, quiet = q[..., 5:35].sigmoid().split(5, -1)
    trade = p * (1 - live) * back
    keep = p * (up if Net.kind == "joint" else live * up + (1 - live) * down)
    loss = (p - keep) * lose
    core = torch.stack(
        [
            p.sum(-1),
            (p * live).sum(-1),
            trade.sum(-1),
            keep.sum(-1),
            keep[..., 2:].sum(-1),
            (keep * quiet)[..., 2:].sum(-1),
            loss.sum(-1),
            keep[..., 0],
        ],
        -1,
    )
    raw = F.pad(q[..., 35:], (0, 0, 0, 1)).softmax(2)[..., :50, :]
    return torch.cat([core, raw], -1)


def output(b, s, k, q):
    assert not (q * ~b["possible"][..., None]).any()
    assert q.sum(1).max() <= 1.00001
    assert (q[..., 3] + q[..., 6] <= q[..., 0] + 1.0e-6).all()
    assert (q[..., 5] <= q[..., 4] + 1.0e-6).all()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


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
    run(Net, target, objective, decode, MAIN, TEST, design, output)
