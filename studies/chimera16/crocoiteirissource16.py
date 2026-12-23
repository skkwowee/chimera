"""Spectator emission proxies. Freeze positions before emissions.
No acoustic simulation, source IDs in features or proof of hearing."""

import numpy as np
from crocoiteirispersonal16 import FILE as PERSONAL
from crocoiteirispersonal16 import (
    ROOT,
    base,
    development,
    events,
    fit,
    forward,
    g,
    rotate,
    sample,
    torch,
    visual,
)

FILE = ROOT / "crocoiteirissource-response-local.npz"


def cues(z, a):
    s, q, w = [a[k] for k in ("s", "q", "w")]
    x = z["x"][s, 8]
    live = x[:, :, 5] > 0
    n = len(s)
    slot = np.arange(10)
    others = live[:, None, :] & (slot[:, None] != slot[None, :])
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    count = events(z)
    store = {}
    rows = np.arange(n)[:, None]
    perm = rotate(live)
    for h, j in ((8, 4), (16, 5)):
        early = z["x"][s, j]
        delta = early[:, None, :, :3] - early[:, :, None, :3]
        dist = np.linalg.norm(delta, axis=3).clip(1)

        def align(pose, early=early):
            diff = early[:, None, :, :3] - pose[:, :, None, :3]
            vector = forward(pose[:, :, 3:5].reshape(-1, 2)).reshape(n, 10, 3)
            return ((diff * vector[:, :, None]).sum(3) / np.linalg.norm(diff, axis=3).clip(1)).clip(-1, 1)

        now = align(x)
        old = align(early)
        before = align(z["x"][s, 1 if j == 4 else 2])
        for name, radius in (("shot", 1700), ("step", 850)):
            pulse = count(name, h - 8, h, clock).clip(0, 3)
            for mode in ("real", "wrong", "before", "reverse", "team", "enemy", "binary", "stale"):
                e = pulse[rows, perm] if mode == "wrong" else pulse
                if mode == "stale":
                    e = count(name, h - 24, h - 16, clock).clip(0, 3)
                valid = others.copy()
                if mode == "team":
                    valid &= slot[:, None] // 5 == slot // 5
                if mode == "enemy":
                    valid &= slot[:, None] // 5 != slot // 5
                strength = np.exp(-dist / radius) * valid * e[:, None]
                if mode == "binary":
                    strength = ((dist < radius) & valid & (e[:, None] > 0)).astype("f")
                first, second = (before, old) if mode == "before" else (old, now)
                if mode == "reverse":
                    first, second = -first, -second
                fields = [
                    strength,
                    strength * first,
                    strength * second,
                    strength * (second - first),
                    strength * np.exp(8 * (second - 1)),
                ]
                values = np.stack([v.sum(2) for v in fields], 2)
                key = name, mode
                store[key] = store.get(key, 0) + values[q, w]
    a["shot"] = store["shot", "real"][:, 0] > 0
    a["step"] = store["step", "real"][:, 0] > 0

    def make(mode):
        kind = mode if mode in ("wrong", "before", "reverse", "binary", "stale") else "real"
        parts = []
        for name in ("step", "shot"):
            v = store[name, kind].copy()
            if mode in ("team", "enemy"):
                v = store[name, mode].copy()
            if mode == "mix":
                v = store[name, "team"].copy()
            if mode == "mix" and name == "step":
                v = store[name, "enemy"].copy()
            if mode == "count":
                v[:, 1:] = 0
            if mode in ("mute", "step", "shot") and mode != name:
                v *= 0
            if mode == "level":
                v[:, 1:] = 0
            if mode == "start":
                v[:, 2:] = 0
            parts.append(v)
        return np.column_stack(parts)

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, public, self_ = base(z, d)
    lookup, _ = visual(z, a)
    u = a["u"]
    with np.load(PERSONAL) as f:
        np.testing.assert_array_equal(u, f["u"])
        np.testing.assert_array_equal(a["y"], f["y"])
    make = cues(z, a)
    print(len(u), a["shot"].sum(), a["step"].sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("mute", "real", "team", "enemy", "mix", "binary", "stale"):
            if split != "strict" and mode == "mix":
                continue
            v = np.c_[public, self_, lookup["vision"], make(mode)]
            a[split + "_" + mode] = fit(v.astype("f"), a["y"], tr[:, u], te[:, u], 345, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
