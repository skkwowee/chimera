"""Predict the first sampled turn before any reaction to the injury.
Pose and event histories end at -1. Trigger models also receive
the reported source and victim at zero. No later survival filter.
"""

import time

import numpy as np
from competition16 import degrees
from crocoiteaidnet16 import g, k, m, rotate, tensor, torch
from crocoiteechonet16 import wrap
from crocoiteonsetrays16 import FILE as RAYS
from crocoiteonsetrays16 import ROOT, development, sample

F = torch.nn.functional
FILE = ROOT / "crocoiteonsetnet-graph-local.npz"
STEPS = 200
BATCH = 40


def at(z, h):
    ix = np.searchsorted(z["off"], h)
    assert z["off"][ix] == h
    return z["x"][:, ix]


def rays(z):
    with np.load(RAYS) as f:
        for k0 in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k0], f[k0])
        return f["rays"]


def events(z):
    log = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, u, _, _, kind, _ = f["events"].T
    ok = (u >= 0) & (kind == 3)
    log["step"] = np.sort((100 * r[ok].astype(np.int64) + u[ok]) * 10**7 + t[ok])
    clock = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]

    def count(name, a, b, key=clock):
        times = log[name]
        return np.searchsorted(times, key + b, "right") - np.searchsorted(times, key + a, "right")

    return count


def targets(z):
    count = events(z)
    now = at(z, -1)
    seq = z["x"][:, np.searchsorted(z["off"], [8, 16, 24, 32])]
    angle = wrap(seq[:, :, :, 3] - now[:, None, :, 3])
    crossed = (abs(angle) >= 12) & (seq[:, :, :, 5] > 0)
    first = np.argmax(crossed, 1)
    turn = np.take_along_axis(angle, first[:, None, :], 1)[:, 0]
    signed = np.where(crossed.any(1), np.sign(turn), 0)
    time = np.where(crossed.any(1), (first + 1) * 8, 999)
    pair = (100 * z["r"][:, None].astype(np.int64) + 10 * np.arange(10) + z["i"][:, None]) * 10**7 + z["t"][:, None]
    y = np.stack(
        [
            signed > 0,
            signed < 0,
            count("shot", 0, 32) > 0,
            count("dead", -1, 128) > 0,
            count("pair", 0, 128, pair) > 0,
            count("take", 0, 64) > 0,
        ],
        2,
    )
    return y, time


def features(z):
    prior, a, b, c = [at(z, h) for h in (-32, -16, -8, -1)]
    live = z["live"]
    links = rays(z)
    count = events(z)
    side = np.arange(10) // 5
    yaw = np.deg2rad(c[:, :, 3])

    def spin(x):
        return wrap(c[:, :, 3] - x[:, :, 3]).clip(-45, 45) / 30

    def travel(x):
        dx, dy = (c[:, :, :2] - x[:, :, :2]).transpose(2, 0, 1)
        return np.stack([dx * np.cos(yaw) + dy * np.sin(yaw), dy * np.cos(yaw) - dx * np.sin(yaw)], 2)

    state = np.stack(
        [
            live,
            c[:, :, 5] / 100,
            c[:, :, 6] / 100,
            c[:, :, 7] / 4500,
            c[:, :, 8].clip(0, 30) / 30,
            c[:, :, 9],
            c[:, :, 10],
            c[:, :, 11],
            c[:, :, 14] > 0,
            c[:, :, 4] / 90,
            np.broadcast_to(side, live.shape),
        ],
        2,
    )
    movement = np.concatenate([np.stack([spin(b), spin(a), spin(prior)], 2), travel(b) / 32, travel(a) / 64], 2)

    def recent(end):
        return np.stack([count(name, end - 32, end).clip(0, 4) / 2 for name in ("shot", "step", "give", "take")], 2)

    sound = recent(-1)
    older = recent(-33)
    delta = c[:, None, :, :3] - c[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=3).clip(1)
    bearing = np.arctan2(delta[:, :, :, 1], delta[:, :, :, 0]) - yaw[:, :, None]
    alignment = degrees(c)
    social = np.stack(
        [
            np.broadcast_to(side[:, None] == side, dist.shape),
            np.exp(-dist / 850),
            np.sin(bearing),
            np.cos(bearing),
            delta[:, :, :, 2] / dist,
            np.exp(-alignment / 10),
            np.exp(-alignment.transpose(0, 2, 1) / 10),
        ],
        3,
    )
    visible = links.transpose(0, 2, 3, 1, 4).reshape(len(c), 10, 10, 6)
    peer = rotate(live)
    row = np.arange(len(c))
    slots = np.arange(10)

    def make(mode):
        roles = []
        for key in ("i", "j"):
            actor = z[key]
            if mode == "wrong":
                actor = peer[row, actor]
            flag = slots == actor[:, None]
            if mode == "state" or (mode == "nosource" and key == "i") or (mode == "novictim" and key == "j"):
                flag[:] = False
            roles.append(flag)
        cue = sound.copy()
        if mode == "older":
            cue = older
        if mode == "mute":
            cue[:, :, :2] = 0
        if mode == "swap":
            cue = cue[row[:, None], peer]
        unit = np.concatenate([state, movement if mode != "still" else movement * 0, cue, np.stack(roles, 2)], 2)
        edge = np.concatenate([social, visible if mode != "blind" else visible * 0], 3)
        return tensor((unit * live[:, :, None]).astype("f")), tensor(edge.astype("f"))

    return make


class Graph(torch.nn.Module):
    def __init__(self, n, d, b):
        super().__init__()

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.4 / a**0.5))

        self.node = layer(d, 32)
        self.sender = layer(d, 24)
        self.edge = layer(b, 24)
        self.mix = layer(80, 32)
        self.out = layer(32, 6)
        self.eye = tensor(np.eye(10, dtype=bool))

    def forward(self, x, e):
        n, t = x.shape[:2]
        node = x.flatten(1, 2) @ self.node
        sender = (x.flatten(1, 2) @ self.sender).reshape(n, t, 1, 10, 24)
        msg = F.silu((e.flatten(1, 3) @ self.edge).reshape(n, t, 10, 10, 24) + sender)
        valid = (x[:, :, :, 0].unsqueeze(2) > 0) & ~self.eye
        msg = msg * valid.unsqueeze(-1)
        pool = torch.cat([msg.amax(3), msg.sum(3) / 4], 3).flatten(1, 2)
        h = F.silu(torch.cat([node, pool], 2) @ self.mix)
        return (F.dropout(h, 0.14, self.training) @ self.out).reshape(n, t, 10, 6)


def fit(x, e, y, tr, te, seed):
    torch.manual_seed(seed)
    net = Graph(len(tr), x.shape[-1], e.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = x[ix]
        loss = F.binary_cross_entropy_with_logits(net(v, e[ix]), y[ix], reduction="none")
        (loss * v[..., 0:1]).sum().div(640).backward()
        opt.step()
        if step >= 120:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS - 120))
        result = np.zeros((len(y), 10, 6), "f")
        for block in range(0, te.sum(1).max(), 256):
            indexes = [np.flatnonzero(h)[block : block + 256] for h in te]
            ids = tensor(np.stack([np.resize(j, 256) for j in indexes]))
            out = (net(x[ids], e[ids]).sigmoid() * x[ids][..., 0:1]).cpu().numpy()
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    d = development()[0]
    z = sample()
    make = features(z)
    y = tensor(targets(z)[0].astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("state", "full", "wrong", "nosource", "novictim", "mute", "swap", "older", "blind", "still"):
            if split != "strict" and mode not in ("state", "full", "nosource", "mute"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed) for seed in (101, 102)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + mode] = p
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
