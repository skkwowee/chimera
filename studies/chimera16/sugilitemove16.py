"""Sugilite. Forecast supporting movement from all ten players.

At each post-kill pause predict which players will live and close,
withdraw or stay, and who will be within 600 units of the objective.
The structured forecast combines individual movement probabilities
to predict co-advances, newly reaching the objective with a teammate,
and arrival with opposition present. Assume independent player outcomes
conditional on features, within a single seed only. Each direct head
receives the same representation and deterministic eligibility mask.
Also compare heads that receive the other nine players' learned state
summaries and controls for wrong player, timing, shot or step pulses
and motion. Primary is summed join Brier versus direct using Pool.
All targets stop at the 1.5s horizon or round end. Development only.
"""

import time

import numpy as np
from gapfresh16 import rotate
from iolitegrid16 import PREFIX
from sugilitenet16 import OUT, SPLIT, access, add, load, prepare, tensor, torch
from tanzanitenet16 import SEEDS, F, fit

MAIN = ("pool", "solo", "still")
TEST = ("peer", "reverse", "shift", "swap", "silent", "stale", "direct", "noenemy", "pulse", "wrong")


def path(s, k):
    return OUT / f"sugilitemove-{s}-{k}-local.npz"


def extra(z):
    with np.load(PREFIX) as f:
        for c in ("tick", "r"):
            np.testing.assert_array_equal(f[c], z[c])
        i = f["index"]
        a = f["pos"][i[:, None], :, z["order"]]
        b = f["events"][i[:, None], :, z["order"]]
    assert a.shape[:3] == (len(i), 10, 8)
    np.testing.assert_array_equal(a[:, :, 7], z["pos"][:, 2])
    return a, b


def features(z, k):
    a, b = z["prefix"]
    n = len(a)
    alive = a[:, :, 7, 5] > 0
    peer = rotate(alive)
    row = np.arange(n)[:, None]
    d = np.diff(a[..., :3], axis=2)
    yaw = np.deg2rad(a[..., 3])
    dx = d[..., 0] * np.cos(yaw[..., 1:]) + d[..., 1] * np.sin(yaw[..., 1:])
    dy = d[..., 1] * np.cos(yaw[..., 1:]) - d[..., 0] * np.sin(yaw[..., 1:])
    speed = np.linalg.norm(d[..., :2], axis=3)
    turn = np.diff(yaw, axis=2)
    traj = np.stack([dx / 32, dy / 32, speed / 32, np.sin(turn), 1 - np.cos(turn), d[..., 2] / 24], 3)
    if k == "reverse":
        traj = traj.copy()
        traj[..., [0, 1, 3, 5]] *= -1
    if k == "stale":
        traj = np.roll(traj, 4, 2)
        b = np.roll(b, 4, 2)
    if k == "wrong":
        b = b[row, peer]
    if k == "peer":
        traj = traj[row, peer]
    if k == "silent":
        b = b.copy()
        b[..., :2] = False
    if k == "pulse":
        b = 0 * b
    if k == "still":
        traj *= 0
    # Distance to the radius boundary and continuity of approach.
    v = z["main"]
    if k == "peer":
        v = v[row, peer]
    if k == "swap":
        v = np.where(z["post"][:, None, None], v, z["alt"])
    offset = (v[:, :, 3:4] - v) / 125
    if k == "reverse":
        offset *= -1
    if k == "still":
        offset *= 0
    r = (v[:, :, 3] - 600) / 200
    bias = np.stack(
        [
            r.clip(-2, 2),
            abs(r).clip(0, 3),
            np.tanh(r),
            np.tanh(r + offset[:, :, 4]),
            np.tanh(r - 2 * offset[:, :, 2]),
            np.tanh(offset[:, :, 1]),
            np.tanh(offset[:, :, 0]),
        ],
        -1,
    )
    u = np.concatenate([traj.reshape(n, 10, -1), b.reshape(n, 10, -1), bias], -1) * alive[..., None]
    return u.reshape(n, 2, 5, -1).astype("f")


def design(z, k, base):
    x, e = base if k not in ("silent", "still") else prepare(z, k)
    a = tensor(access(z, "freeze" if k == "still" else k))
    f = tensor(features(z, k))
    near = tensor((z["main"][:, :, 3] <= 600).reshape(len(x), 2, 5, 1).astype("f"))
    if k == "noenemy":
        e = torch.cat([torch.zeros_like(e[..., :-1]), e[..., -1:]], -1)
    return torch.cat([x, a, f, near], -1), e


class Rotate(torch.nn.Module):
    kind = "pool"

    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.pair = weight(de - 1, 16)
        self.player = weight(da, 32)
        self.mix = weight(16, 32, 0.7)
        self.ally = weight(32, 32, 0.35)
        self.enemy = weight(32, 32, 0.35)
        self.goal = weight(32, 12, 0.4)
        self.shift = tensor(np.array([-0.8, -1.5, -2.5, -1, -0.9, -1.8, -4.0, -0.4, -1.5, -1.4, -2.8, -5.0], "f"))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 12, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        valid = e[..., -1] > 0
        live = valid.any(-1)
        msg = F.silu(e[..., :-1].reshape(n, b * 50, -1) @ self.pair)
        v = msg.reshape(n, b * 10, 5, 16).masked_fill(~valid.reshape(n, b * 10, 5, 1), 0).amax(2)
        h = F.silu(x.reshape(n, b * 10, -1) @ self.player + v @ self.mix)
        p = h.reshape(n, b, 2, 5, 32) * live[..., None]
        summed = p.sum(3, keepdim=True)
        if self.kind != "solo":
            h = h + (summed - p).reshape(n, b * 10, 32) @ self.ally / 2
            h = h + (summed.flip(2).expand_as(p).reshape(n, b * 10, 32) @ self.enemy) / 2
        logits = F.dropout(h, 0.18, self.training) @ self.goal + self.shift + self.bias
        near = x[..., -1] > 0
        allow = torch.stack([live, live, ~near, near, live, live, live, ~near], -1) & live[..., None]
        return logits.reshape(n, b, 2, 5, 12), allow


def objective(out, y, k):
    p, ok = out
    flat = F.binary_cross_entropy_with_logits(p[..., 4:], y, reduction="none") * ok
    flat = flat.sum(-1)
    event = y[..., [0, 1, 6]]
    action = F.pad(p[..., :3], (0, 1)).logsumexp(-1) - (p[..., :3] * event).sum(-1)
    close = F.binary_cross_entropy_with_logits(p[..., 3], y[..., 5], reduction="none") * (1 - y[..., 6])
    loss = flat if Rotate.kind == "direct" else action + close + 0.5 * flat
    return (loss * ok[..., 0]).mean((1, 2, 3)).sum()


def forecast(out):
    p, ok = out
    adv, back, dead, _ = F.pad(p[..., :3], (0, 1)).softmax(-1).unbind(-1)
    live = ok[..., 0]
    near = p[..., 3].sigmoid() * (1 - dead) * live
    adv = adv * live

    def other(q):
        miss = (1 - q).clamp_min(1.0e-6)
        return (1 - miss.prod(3, keepdim=True) / miss).clamp(0, 1)

    together = near * other(near)
    enemy = 1 - (1 - near).prod(3, keepdim=True).flip(2)
    tree = torch.stack([adv, back, together, near, adv * other(adv), near, dead, together * enemy], -1)
    return torch.cat([tree * ok, p[..., 4:].sigmoid() * ok], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    z["prefix"] = extra(z)
    y = tensor(z["actions"].reshape(-1, 2, 5, 8).astype("f"))
    base = prepare(z, "squad")
    for k in MAIN + TEST:
        Rotate.kind = k
        args = (*design(z, k, base), y)
        for s in SPLIT if k in MAIN else ("strict",):
            start = time.monotonic()
            q = (
                torch.stack([fit(args, z[s], "long", seed, Rotate, objective, forecast) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1
            assert (q[..., 7] <= q[..., 2] + 1e-6).all()
            assert not (q.reshape(len(q), 10, 16) * (z["pos"][:, 2, :, 5, None] <= 0)).any()
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=np.rint(q * 65535).astype("u2"))
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
