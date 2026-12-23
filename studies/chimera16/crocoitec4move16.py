"""Forecast live reach two seconds later for every player and site.
Endpoint is in-round occupancy. Death and earlier round endings
set both site scores to zero. Held future coordinates supply labels
only. The route ray control changes approach danger but preserves
each player's own view, position and present health.
"""

import time

import numpy as np
from crocoitebuysite16 import ROOT, F, approach, development, features, g, keys, m, rotate, sample, tensor, torch
from crocoitec4carry16 import inventory
from crocoitec4path16 import FILE as PATH

FILE = ROOT / "crocoitec4move-reach-local.npz"
STEPS = 235


def reach(d, z, x):
    return approach(d, dict(x=x[:, None].repeat(2, axis=1), live=x[:, :, 5] > 0, r=z["r"]))[:, :, :, 0]


def future(d, z):
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        idx = keys(f["r"], f["tick"], f["i"], f["j"])
        order = np.argsort(idx)
        goal = keys(z["r"], z["tick"], z["i"], z["j"])
        a = order[np.searchsorted(idx[order], goal)]
        np.testing.assert_array_equal(idx[a], goal)
        h = np.flatnonzero(f["off"] == 160).item()
        x = f["x"][a, h]
        assert not ((x[:, :, 5] > 0) & ~z["live"]).any()
    return reach(d, z, x), x[:, :, 5] > 0


def inputs(d, z):
    core = features(d, z)("route").cpu().numpy().transpose(0, 2, 1, 3)
    v = core[:, :, :, 21]
    np.testing.assert_allclose(v, reach(d, z, z["x"][:, 2]), atol=1e-6)
    before = reach(d, z, z["x"][:, 1])
    live = z["live"]
    side = np.broadcast_to(np.arange(10) < 5, live.shape)
    carrier = np.pad(inventory(z)[1][:, :, 0], ((0, 0), (0, 5)))
    peer = rotate(live)
    row = np.arange(len(v))[:, None]
    t = (z["t"] - z["start"]) / 6400
    with np.load(PATH) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(f[key], z[key])
        ray = f["ray"]
        angle = f["cone"]
    gate = np.stack([ray.any(4).mean(3), (ray * angle).max(4).mean(3)], 3)

    def make(name):
        x = core.copy()
        context = gate.copy()
        speed = (v - before).clip(-0.15, 0.15) * 8
        if name == "wrong":
            context = gate[row, peer]
        if name == "reverse":
            speed = -speed
            x[:, :, :, 23] *= -1
        if name == "nopoint":
            context *= 0
        if name == "mute":
            x[:, :, :, [13, 14, 19, 20]] = 0
        if name == "blind":
            x[:, :, :, 8:12] = 0
        if name == "still":
            x[:, :, :, [12, 23]] = 0
            speed *= 0
        if name == "swap":
            x[:, :, :, 13:21] = core[row, peer, :, 13:21]
        if name == "base":
            x[:, :, :, 8:21] = 0
            x[:, :, :, 23] = 0
            speed *= 0
            context *= 0
        extra = np.stack([side, carrier, np.broadcast_to(t[:, None], live.shape)], 2)
        h = np.concatenate([x, context, speed[:, :, :, None], np.repeat(extra[:, :, None], 2, 2)], 3)
        return tensor((h * live[:, :, None, None]).astype("f"))

    return make


class Net(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.3 / a**0.5))

        self.unit = layer(d, 24)
        self.relay = layer(72, 24)
        self.head = layer(24, 3)

    def forward(self, x):
        n, t = x.shape[:2]
        h = F.silu(x.flatten(1, 3) @ self.unit).reshape(n, t, 2, 5, 2, 24)
        side = h.sum(3, keepdim=True) / 3
        v = torch.cat([h, side.expand_as(h), side.flip(2).expand_as(h)], 5)
        y = F.dropout(F.silu(v.flatten(1, 4) @ self.relay), 0.15, self.training) @ self.head
        return y.reshape(n, t, 10, 2, 3)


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
        result = np.zeros((len(y), 10, 2, 3), "f")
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
    make = inputs(d, z)
    v, alive = future(d, z)
    now = reach(d, z, z["x"][:, 2])
    y = tensor(np.stack([v, v > 0.6, (v > now + 0.08) & alive[:, :, None]], 3).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "full", "still", "nopoint", "wrong", "mute", "swap", "blind"):
            if split != "strict" and mode not in ("base", "full", "still", "nopoint"):
                continue
            x = make(mode)
            save[split + "_" + mode] = np.mean([fit(x, y, tr, te, seed) for seed in (359, 360)], 0)
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
