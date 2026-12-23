"""Ten-player forecast from aim error in world units and competition
for attention at the +32 landmark. Head and torso error share a
smoke-adjusted visibility flag. Crossfire and competing targets use
only other live players. Rotations swap the extra context within sides.
All angles are pose proxies, with no recoil or projectile simulation.
"""

import time

import numpy as np
from crocoiteaidnet16 import ROOT, design, development, g, rotate, sample, targets, tensor, torch, train

FILE = ROOT / "crocoitebuynet-focus-local.npz"


def context(z, h):
    x = z["x"][:, h]
    clear = z["clear"][:, 1 if h == 0 else 2]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)

    def miss(target):
        delta = target[:, None] - eye[:, :, None]
        along = (delta * forward[:, :, None]).sum(3).clip(0)
        return np.linalg.norm(delta - along[:, :, :, None] * forward[:, :, None], axis=3)

    head, torso = miss(eye), miss(body)
    dist = np.minimum(head, torso)
    aimed = clear * np.exp(-dist / 25)
    raw = np.stack([clear * np.exp(-head / 10), clear * np.exp(-torso / 15), aimed, np.exp(-dist / 60)], 3)

    def other(v, axis):
        return (v.sum(axis, keepdims=True) - v).clip(0, 1)

    group = np.stack([other(aimed, 1), other(aimed, 2), other(clear.astype("f"), 1), other(clear.astype("f"), 2)], 3)
    return raw, group


def build(z):
    base = design(z)("full")
    a, b = np.indices((5, 5)).reshape(2, -1)
    b += 5
    peer = rotate(z["live"])
    row = np.arange(len(peer))[:, None]
    now = context(z, 2)
    old = context(z, 0)

    def make(name):
        raw, group = old if name == "prior" else now
        if name == "focus":
            group = group * 0
        if name == "group":
            raw = raw * 0
        v = np.concatenate([raw, group], 3)

        def get(i, j):
            if name == "wrong":
                return v[row, peer[:, i], peer[:, j]]
            return v[:, i, j]

        extra = np.concatenate([get(a, b), get(b, a)], 2)
        if name == "base":
            extra *= 0
        valid = z["live"][:, a] & z["live"][:, b]
        return torch.cat([base, tensor((extra * valid[:, :, None]).astype("f"))], 2)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = build(z)
    a, b, *_, dead = targets(z)
    y = tensor(np.stack([(z["hurt"] <= 16) & z["live"], (z["hurt"] <= 64) & z["live"], dead], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    print("rows", len(a), len(np.unique(z["r"])), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "combined", "focus", "group", "wrong", "prior"):
            if split != "strict" and name not in ("base", "combined", "focus"):
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, 10:21].sum(1), 1, atol=2e-6)
            assert p[:, :10][~z["live"]].max() < 1e-6
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
