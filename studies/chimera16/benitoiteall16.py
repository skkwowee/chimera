"""Benitoite. Price each of ten players' risks in a common battle.

At every eligible quiet-pair pause include all living players, after
reordering the two sides. Each potential victim has five possible
opposing gun killers and a null. Conditional on killer predict whether
the killer survives through three seconds or is traded in time by a
surviving teammate. Compare to direct six-way logits. Reuse the same
network for both sides. The edge to the shooter includes both players'
pressure from every other opponent, computed by excluding that edge.
All activity uses prefix records only. Forecasts are spectator only.
Primary downstream comparison adds forecast gun losses, secure kills
and trades to the direct team win model. Overlapping development rows.
"""

import time

import numpy as np
from benitoitecross16 import RAYS, pulses
from benitoitescore16 import OUT, SPLIT, saved
from gapfresh16 import rotate
from tanzanitenet16 import SEEDS, F, fit, tensor, torch

MAIN = ("squad", "alone")
TEST = ("silent", "rotate", "still", "veil", "inactive", "long")


def path(s, k):
    return OUT / f"benitoiteall-{s}-{k}-local.npz"


def result(z):
    order = z["order"].reshape(-1, 2, 5)
    row = np.arange(len(order))[:, None, None]
    rivals = order[:, ::-1, None, :]
    death = z["dead"][row, order]
    enemy = z["killer"][row, order]
    kill = enemy[..., None] == rivals
    source = enemy.clip(max=9)
    ret = z["killer"][row, source]
    later = z["dead"][row, source]
    traded = (
        (ret < 10)
        & (ret != order)
        & (later > death)
        & (later - death <= 96)
        & (z["dead"][row, ret.clip(max=9)] > later)
    )
    clean = later > 192
    y = np.stack([kill, kill & clean[..., None], kill & traded[..., None]], -1)
    live = z["pos"][:, 2, :, 5].reshape(-1, 2, 5) > 0
    valid = live[..., None] & live[:, ::-1, None, :]
    assert not (kill & ~valid).any()
    assert (y[..., 1:].sum(-1) <= y[..., 0]).all()
    return y.astype("f")


def prepare(z, k):
    pos = z["pos"][:, 2]
    n = len(pos)
    old = z["pos"][:, 1]
    live = pos[..., 5] > 0
    flash = pos[..., 14] > 0
    ready = (pos[..., 8] > 0) & (pos[..., 9] == 0)
    pace = np.linalg.norm(pos[..., :2] - old[..., :2], axis=2) / 60
    reports = z["reports"]
    if k == "rotate":
        reports = reports[np.arange(n)[:, None], rotate(live)]
    if k == "silent":
        reports = reports * 0
    if k == "inactive":
        flash = flash * 0
        ready = live
    turn = np.deg2rad(pos[..., 3] - old[..., 3])
    x = np.stack(
        [
            pos[..., 5] / 100,
            pos[..., 6] / 100,
            pos[..., 7] / 5000,
            ready,
            flash,
            pace,
            pos[..., 10],
            pos[..., 11],
            np.sin(turn),
            np.cos(turn),
            *reports.transpose(2, 0, 1),
            (old[..., 5] - pos[..., 5]) / 100,
            z["order"] == z["initiator"][:, None],
            z["order"] < 5,
        ],
        -1,
    )
    x = x.reshape(n, 2, 5, -1).astype("f")
    active = live.reshape(n, 2, 5)
    x *= active[..., None]
    rays = z["matrix"].astype("f")
    if k == "still":
        rays = np.broadcast_to(rays[..., :1, :], rays.shape)
    rays = np.stack([rays[:, 0], rays[:, 1].swapaxes(1, 2)], 1)
    light, smoke, aim = np.moveaxis(rays, -1, 0)
    line = light if k == "veil" else light * (1 - smoke)

    def flip(v):
        return v[:, ::-1].swapaxes(2, 3)

    coords = pos[..., :3].reshape(n, 2, 5, 3)
    dist = np.linalg.norm(coords[:, :, :, None] - coords[:, ::-1, None, :], axis=4)
    near = np.exp(-dist / 750)
    force = aim * line * (0.25 + 0.75 * x[..., 3, None, None]) * (1 - 0.8 * x[..., 4, None, None])
    sender = x[:, ::-1, None]
    use = active[..., None] & active[:, ::-1, None, :]
    edge = np.concatenate([line, aim, force, near[..., None]], 4)
    # For each ordered edge, other incoming pressure on the potential
    # victim and shooter. No pressure from the counterpart is retained.
    outside = (flip(force).sum(3, keepdims=True) - flip(force)).clip(0, 1)
    if k == "alone":
        outside *= 0
    add = np.concatenate(
        [
            edge,
            flip(edge),
            outside,
            flip(outside),
            outside * force,
            flip(outside) * flip(force),
            np.broadcast_to(sender, (*near.shape, x.shape[3])),
        ],
        -1,
    )
    add *= use[..., None]
    return tensor(x), tensor(np.concatenate([add, use[..., None]], -1).astype("f"))


class Response(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.edge = weight(de - 1, 24)
        self.me = weight(da, 24)
        self.head = weight(24, 5, 0.45)
        self.shift = tensor(np.array([-4.0, 1.4, 0.5, -4.2, -6.0], "f"))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 5, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        p = e[..., :-1].reshape(n, b * 50, -1) @ self.edge
        a = (x.reshape(n, b * 10, -1) @ self.me).reshape(n, b * 10, 1, 24)
        h = F.silu(p.reshape(n, b * 10, 5, 24) + a)
        v = F.dropout(h.flatten(1, 2), 0.13, self.training) @ self.head + self.shift + self.bias
        return v.reshape(n, b, 2, 5, 5, 5).masked_fill(e[..., -1:] <= 0, -1e4)


def raw(p):
    return F.pad(torch.cat([p[..., :1], p[..., 3:]], -1), (0, 0, 0, 1))


def loss(p, y, k):
    logits = raw(p)
    ce = logits.logsumexp(4) - (logits[..., :5, :] * y).sum(4)
    hit, secure, trade = y.unbind(-1)
    risk = torch.stack([hit, hit - secure], -1)
    binary = (F.softplus(p[..., 1:3]) * risk - y[..., 1:] * p[..., 1:3]).sum((-1, -2))
    return (ce[..., 0] + binary + 0.5 * ce[..., 1:].sum(-1)).mean((1, 2, 3)).sum()


def forecast(p):
    dir = raw(p).softmax(4)[..., :5, :]
    kill = dir[..., 0]
    a, b = p[..., 1:3].sigmoid().unbind(-1)
    return torch.stack([kill, kill * a, kill * (1 - a) * b, dir[..., 1], dir[..., 2]], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = saved()
    z["reports"] = pulses(z)
    with np.load(RAYS) as f:
        for c in ("tick", "r"):
            np.testing.assert_array_equal(f[c], z[c])
        z["matrix"] = f["rays"]
    y = result(z)
    print("kill, clean, trade", y.sum((0, 1, 2, 3)), flush=True)
    goal = tensor(y)
    for k in MAIN + TEST:
        args = (*prepare(z, k), goal)
        for s in SPLIT if k in MAIN else ("strict",):
            start = time.monotonic()
            q = (
                torch.stack([fit(args, z[s], k, seed, Response, loss, forecast) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0 and q.sum(3).max() < 1.00001
            assert (q[..., 1] + q[..., 2] <= q[..., 0] + 1e-6).all()
            assert not (q * (args[1][..., -1:] == 0).cpu().numpy()).any()
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
