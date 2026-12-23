"""Predict future yaw, gunfire and movement from a listener's frame.
Retain the strongest weighted enemy shot and step. Use cached poses
at or before the event and listener yaw at decision. The current
control recomputes both poses at decision. Forecast all living players.
"""

import time

import numpy as np
from crocoitec4move16 import ROOT, F, development, future, g, inputs, reach, rotate, sample, tensor, torch
from crocoiteechorays16 import FILE as RAYS
from crocoiteechorays16 import k, poses

STEPS = 235
FILE = ROOT / "crocoiteechonet-direction-local.npz"


def wrap(angle):
    return (angle + 180) % 360 - 180


def targets(z, d):
    off, x = poses(z)
    anchor = z["x"][:, 2]
    after = x[:, np.searchsorted(off, 64)]
    turn = wrap(after[:, :, 3] - anchor[:, :, 3])
    held = after[:, :, 5] > 0
    at = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]
    shot = k.events()["shot"]
    fire = np.searchsorted(shot, at + 32, "right") > np.searchsorted(shot, at, "right")
    y = np.stack([held & (turn > 12), held & (turn < -12), fire, (z["die"] <= 128)], 2)
    now = reach(d, z, z["x"][:, 2])
    later, alive = future(d, z)
    return np.concatenate(
        [np.repeat(y[:, :, None], 2, 2), ((later > now + 0.08) & alive[:, :, None])[:, :, :, None]], 3
    )


def read(z):
    with np.load(RAYS) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(f[key], z[key])
        return dict(f)


def sound(z, f, kind):
    p, v = np.where(f["eligible"] & (f["h"][:, None] // 2 == int(kind == "older")))
    u = f["u"][p]
    r = f["row"][p]
    step = f["h"][p] % 2
    now = z["x"][:, 2]
    delta = f["delta"][p, v].copy()
    view = ~(f["wall"][p, v] | f["smoke"][p, v])
    if kind == "current":
        delta = now[r, u, :3] - now[r, v, :3]
        delta[:, 2] += 45 - 14 * now[r, u, 11] - (64 - 18 * now[r, v, 11])
        view = z["clear"][r, 2, v, u]
    dist = np.linalg.norm(delta, axis=1)
    lag = f["lag"][p]
    score = np.exp(-dist / 1100 - lag / 32)
    valid = (step == 0) | (dist <= 1100)
    if kind == "unseen":
        valid &= ~view
    if kind == "seen":
        valid &= view
    if kind in ("live", "current"):
        valid &= z["live"][r, u]
    if kind == "nostep":
        valid &= step == 0
    if kind == "noshot":
        valid &= step == 1
    if kind == "none":
        valid[:] = False
    bearing = np.arctan2(delta[:, 1], delta[:, 0]) - np.deg2rad(now[r, v, 3])
    h = np.stack([score, np.exp(-dist / 700), lag / 32, np.sin(bearing), np.cos(bearing), view, z["live"][r, u]], 1)
    if kind == "unsigned":
        h[:, 3] = abs(h[:, 3])
    ids = np.flatnonzero(valid)
    order = ids[np.argsort(-score[ids], kind="stable")]
    token = r * 100 + v * 2 + step
    sel = order[np.unique(token[order], return_index=True)[1]]
    a = np.zeros((len(now), 10, 2, 7), "f")
    a[r[sel], v[sel], step[sel]] = h[sel]
    if kind == "wrong":
        a = a[np.arange(len(a))[:, None], rotate(z["live"])]
    return a.reshape(len(a), 10, -1)


def features(d, z):
    f = read(z)
    base = inputs(d, z)("full").cpu().numpy()
    a, b, c = z["x"].transpose(1, 0, 2, 3)
    yaw = np.deg2rad(c[:, :, 3])
    dx, dy = (c[:, :, :2] - b[:, :, :2]).transpose(2, 0, 1)
    history = np.stack(
        [
            wrap(c[:, :, 3] - b[:, :, 3]) / 45,
            wrap(b[:, :, 3] - a[:, :, 3]) / 45,
            (dx * np.cos(yaw) + dy * np.sin(yaw)) / 50,
            (dy * np.cos(yaw) - dx * np.sin(yaw)) / 50,
        ],
        2,
    ).clip(-2, 2)

    def make(mode):
        v = sound(z, f, mode)
        extra = np.concatenate([history, v], 2) * z["live"][:, :, None]
        return tensor(np.concatenate([base, np.repeat(extra[:, :, None], 2, 2)], 3).astype("f"))

    return make


class Net(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.3 / a**0.5))

        self.unit = layer(d, 24)
        self.relay = layer(72, 24)
        self.head = layer(24, 5)

    def forward(self, x):
        n, t = x.shape[:2]
        h = F.silu(x.flatten(1, 3) @ self.unit).reshape(n, t, 2, 5, 2, 24)
        side = h.sum(3, keepdim=True) / 3
        v = torch.cat([h, side.expand_as(h), side.flip(2).expand_as(h)], 5)
        y = F.dropout(F.silu(v.flatten(1, 4) @ self.relay), 0.15, self.training) @ self.head
        return y.reshape(n, t, 10, 2, 5)


def fit(x, y, tr, te, seed):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, 64)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = x[ix]
        loss = F.binary_cross_entropy_with_logits(net(v), y[ix], reduction="none")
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
        result = np.zeros((len(y), 10, 2, 5), "f")
        for block in range(0, te.sum(1).max(), 256):
            indexes = [np.flatnonzero(h)[block : block + 256] for h in te]
            ids = tensor(np.stack([np.resize(j, 256) for j in indexes]))
            out = (net(x[ids]).sigmoid() * x[ids][..., 0:1]).cpu().numpy()
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = features(d, z)
    y = tensor(targets(z, d).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "none",
            "full",
            "wrong",
            "older",
            "unsigned",
            "live",
            "current",
            "unseen",
            "seen",
            "noshot",
            "nostep",
        ):
            if split != "strict" and mode not in ("none", "full", "wrong", "unsigned", "live", "current"):
                continue
            x = make(mode)
            save[split + "_" + mode] = np.mean([fit(x, y, tr, te, seed) for seed in (140, 141, 142)], 0)
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
