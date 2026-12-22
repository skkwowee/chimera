"""Adamite. Can shot reports refresh stale weapon readiness?
Use only reports through a development miss. Advance existing timers
by the age of the last pose. Deduct intervening firearm reports and
estimate the new delay by coarse family, or by the previous observed
gap if plausible. These are estimates, not a game simulation.
Wrong rotates report histories within living teammates.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import RAYS, k
from crocidolitevalue16 import rotate
from erythritenet16 import ROOT, development, g, prepare, targets, tensor, torch, train
from pectolitegun16 import equipment
from pectolitekit16 import FILE as KIT

FILE = ROOT / "adamitenet-reports-local.npz"


def align(f, z):
    ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (z["r"] * 10 + z["u"]) * 10**7 + z["t"])
    for key in ("r", "t", "u"):
        np.testing.assert_array_equal(f[key][ix], z[key])
    return ix


def state(z):
    with np.load(RAYS) as f:
        ix = align(f, z)
        age = f["age"][ix, None]
        ammo = f["pose"][ix, :, 8]
    with np.load(KIT) as f:
        old = f["kit"][align(f, z)]
    clock = (100 * z["r"][:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    shots = k.events()["shot"]
    n = np.searchsorted(shots, clock, side="right")
    count = n - np.searchsorted(shots, clock - age, side="right")
    ago = np.where(n > 0, clock - shots[(n - 1).clip(min=0)], 999).clip(0, 999)
    gap = np.where(n >= 2, shots[(n - 1).clip(min=0)] - shots[(n - 2).clip(min=0)], 999)
    return old, ammo, age, count, ago, gap


def proxy(z):
    old, ammo, age, count, ago, gap = state(z)
    peer = rotate(z["live"])

    def estimate(name):
        if name == "old":
            return old, ammo
        v = old.copy()
        v[:, :, 5] = np.minimum(v[:, :, 4], v[:, :, 5] * np.exp(age / 10))
        if name == "age":
            return v, ammo
        num, lag, period = count, ago, gap
        if name == "wrong":
            num, lag, period = [np.take_along_axis(x, peer, 1) for x in (count, ago, gap)]
        stock = (ammo - num).clip(min=0)
        if name != "timer":
            v[:, :, 4:] *= (stock > 0)[:, :, None]
        else:
            stock = ammo
        if name != "ammo":
            delay = v[:, :, :4] @ np.array([96, 6, 12, 5])
            if name == "cadence":
                delay = np.where((period >= 3) & (period <= 16) & (v[:, :, 0] == 0), period, delay)
            v[:, :, 5] = np.where(num > 0, v[:, :, 4] * np.exp(-np.maximum(delay - lag, 0) / 10), v[:, :, 5])
        return v, stock

    return estimate


def pairs(base, kit, ammo):
    x = base.clone()
    a, b = np.indices((5, 5)).reshape(2, -1)
    b += 5
    v = x[:, :, 0] > 0
    x[:, :, 66:78] = tensor(np.concatenate([kit[:, a], kit[:, b]], 2)) * v[:, :, None]
    x[:, :, [4, 18]] = tensor(np.stack([ammo[:, a], ammo[:, b]], 2).astype("f").clip(0, 30) / 30) * v[:, :, None]
    return x


def add(base, z):
    x = base.view(-1, 5, 5, 78)
    live = (x[:, :, :, 0] > 0).unsqueeze(-1)
    ab = (x[:, :, :, 54:60] + x[:, :, :, 33:34]) * live
    ba = (x[:, :, :, 60:66] + x[:, :, :, 40:41]) * live
    for path in (ab, ba):
        assert ((path == 0) | (path == 1)).all()
    step = tensor(np.array([0, 4, 8, 16, 32, 64], "f"))

    def pressure(q, line, i, j):
        ready = torch.minimum(q[..., i + 5 : i + 6] * torch.exp(step / 10), q[..., i + 4 : i + 5])
        return line * (0.2 + 0.8 * q[..., j : j + 1]) * ready

    f = pressure(x, ab, 66, 30)
    b = pressure(x, ba, 72, 37)

    def one(p, q, r):
        cover = p.sum(1, keepdim=True) - p
        threat = q.sum(1, keepdim=True) - q
        items = [p, q, cover * r, cover * q, threat * r, threat * q]
        return torch.stack([a for v in items for a in (v.mean(-1), v.amax(-1))], -1)

    left = one(f, b, ab)
    right = one(*(v.transpose(1, 2) for v in (b, f, ba))).transpose(1, 2)
    return torch.cat([x, left * live, right * live], -1).flatten(1, 2)


def designs(inputs, z):
    base = equipment(inputs, z)("ready")
    update = proxy(z)
    return lambda name: add(pairs(base, *update(name)), z)


def study(file, build, names, extended):
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = build(inputs, z)
    a, b, *_, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in names:
            if split != "strict" and name not in extended:
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(file, **save)


if __name__ == "__main__":
    study(FILE, designs, ("old", "age", "ammo", "timer", "family", "cadence", "wrong"), ("old", "family", "cadence"))
