"""Apatite. Simultaneous and delayed cover on all 50 kill edges.

For i attacking j, k is any live ally of j other than j and h any live
ally of i other than i. At each projection estimate how much k can bear
on i and how much h can bear on that k. Test pressure without cover,
wrong target, no projections, pooled other-player inputs and demo
reports. Jointly predict the first gun kill, reply and first damage.
Primary strict first 51-class first kill vs matched blank cover.
One race per preplant read. Development spectator only.
"""

import numpy as np
from apatitebank16 import BINS, FILE, OUT
from gapfresh16 import rotate
from petalitenet16 import SEEDS, SPLIT, F, add, fit, inputs, load, tensor, time, torch

MAIN = ("cross", "blank", "still", "cycle")
TEST = ("alone", "silent", "rotate", "veil", "inactive", "unarmed", "flat", "direct", "short", "nohit", "basic")


def path(s, k):
    return OUT / f"apatitenet-{s}-{k}-local.npz"


def cover(e, b, k):
    force = e[..., 12:18]
    n = len(e)
    # Other friendly h on k for each possible shooter i.
    drop = torch.eye(5, dtype=torch.bool, device=e.device).reshape(1, 1, 5, 5, 1, 1)
    guard = force[:, :, None].expand(-1, -1, 5, -1, -1, -1).masked_fill(drop, 0).amax(3)
    if k == "cycle":
        peer = tensor((rotate(b["live"]) % 5).reshape(n, 2, 5)[:, ::-1].copy())
        guard = guard.gather(3, peer[:, :, None, :, None].expand_as(guard))
    if k == "unarmed":
        guard = guard * 0
    incoming = force.flip(1).transpose(2, 3)
    first = guard.cummax(4).values
    # At most one sample later, 250ms except for the final 500ms step.
    soon = guard[..., [1, 2, 3, 4, 5, 5]]
    aligned = torch.maximum(guard, soon)

    def others(a):
        hit = a.amax(3, keepdim=True)
        best = a.argmax(3, keepdim=True)
        alt = a.topk(2, dim=3).values[..., 1:2, :]
        return torch.where(torch.arange(5, device=e.device).reshape(1, 1, 1, 5, 1) == best, alt, hit)

    risk = others(incoming)
    protected = others(incoming * aligned)
    danger = others(incoming * (1 - first))
    items = [risk, protected, danger, force * protected, force * danger, guard * force]
    p = torch.cat(items, -1) * e[..., -1:]
    return p * 0 if k in ("blank", "alone") else p


def design(z, b, k):
    x, e = inputs(z, b, k)
    info = cover(e, b, k)
    return x, torch.cat([e[..., :-1], info, e[..., -1:]], -1)


class Net(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.actor = weight(da, 32)
        self.duel = weight(de - 1, 32)
        self.read = weight(32, 14, 0.45)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 14, device="cuda"))
        self.offset = tensor(
            np.array([-5.5, -5.3, -4.5, 1.8, 1.8, 1.8, 3.0, 3.0, 3.0, -4.8, -5.2, -4.5, -4.0, -4.7], "f")
        )

    def forward(self, x, e):
        n, b = x.shape[:2]
        actor = (x.reshape(n, b * 10, -1) @ self.actor).reshape(n, b * 10, 1, 32)
        duel = (e[..., :-1].reshape(n, b * 50, -1) @ self.duel).reshape(n, b * 10, 5, 32)
        h = F.silu(actor + duel).reshape(n, b * 50, 32)
        raw = F.dropout(h, 0.15, self.training) @ self.read + self.offset + self.bias
        return raw.reshape(n, b, 50, 14).masked_fill(e[..., -1:].reshape(n, b, 50, 1) <= 0, -1e4)


def target(b):
    y = b["y"]
    code = np.searchsorted(BINS, b["lag"])[:, None, None] == np.arange(3)
    hits = np.searchsorted(BINS, b["tick"])[:, None, None] == np.arange(3)
    return np.concatenate([code * y[..., i : i + 1] for i in range(3)] + [hits * y[..., 5:6], y[..., [0, 4]]], -1)


def objective(q, y, _):
    def race(score, event):
        if Net.kind == "flat":
            clock = F.pad(score.flatten(-2), (0, 1)).logsumexp(-1)
        else:
            a = event.sum(2)
            clock = (F.pad(score, (0, 0, 0, 1)).logsumexp(2) * (1 - a.cumsum(-1) + a)).sum(-1)
        return clock - (score * event).sum((2, 3))

    hit = race(q[..., 9:12], y[..., 9:12])
    kill = race(q[..., :3], y[..., :3])
    risk = torch.cat([y[..., :3], y[..., :3] - y[..., 3:6]], -1)
    reply = (F.softplus(q[..., 3:9]) * risk - q[..., 3:9] * y[..., 3:9]).sum((2, 3))
    base = F.pad(q[..., 12:], (0, 0, 0, 1)).logsumexp(2) - (q[..., 12:] * y[..., 12:]).sum(2)
    raw = 0.55 * base[..., 0] + 0.35 * base[..., 1]
    aux = 0 if Net.kind in ("nohit", "direct") else 0.65 * hit
    return (raw + aux + (0 if Net.kind == "direct" else kill + reply)).mean(1).sum()


def decode(q):
    def hazards(t):
        if Net.kind == "flat":
            return F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :150].reshape_as(t)
        p = F.pad(t, (0, 0, 0, 1)).softmax(2)
        return p[..., :50, :] * F.pad(p[..., 50:, :2].cumprod(-1), (1, 0), value=1.0)

    kill = hazards(q[..., :3])
    live = kill * q[..., 3:6].sigmoid()
    trade = (kill - live) * q[..., 6:9].sigmoid()
    hit = hazards(q[..., 9:12])
    core = torch.stack(
        [kill.sum(-1), live.sum(-1), trade.sum(-1), kill[..., 2], (kill - trade)[..., 2], hit.sum(-1)], -1
    )
    raw = F.pad(q[..., 12:], (0, 0, 0, 1)).softmax(2)[..., :50, :]
    return torch.cat([core, raw, kill[..., :1]], -1)


def output(b, s, k, q):
    assert not (q * ~b["possible"][..., None]).any()
    assert q.sum(1).max() <= 1.00001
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
