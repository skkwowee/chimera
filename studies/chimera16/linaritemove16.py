"""Linarite. Compare broad orientation, turning and approach on both sides.
Take two previous poses at least 8 and 24 ticks before the latest pose.
Drop a lag when more than 16 ticks stale or before the local series.
Decompose closing crosshair error into changes from movement and from
heading. Reverse the order of old snapshots, rotate target identities,
or hold the old pose's heading at today's value. Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import RAYS, k, m
from linaritenet16 import ROOT, development, g, labels, prepare, rotate, support, tensor, torch, train
from scoroditevalue16 import eye

FILE = ROOT / "linaritemove-motion-local.npz"


def snapshots(z):
    r, t, u = z["r"], z["t"], z["u"]
    with np.load(RAYS) as f:
        ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (r * 10 + u) * 10**7 + t)
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key][ix], z[key])
        pose = f["pose"][ix]
        age = f["age"][ix]
    stamp = r * 10**7 + t
    out = [(pose, np.ones(len(r), bool))]
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        key = f["r"] * 10**7 + f["tick"]
        a = np.searchsorted(key, stamp, side="right") - 1
        off = f["off"]
        table = f["x"]
        assert (a >= 0).all() and (f["r"][a] == r).all()
        for lag in (8, 24):
            b = np.searchsorted(off, stamp - age - key[a] - lag, side="right") - 1
            dt = stamp - age - key[a] - off[b]
            valid = (b >= 0) & (dt >= lag) & (dt <= lag + 16)
            old = pose.copy()
            old[valid] = table[a[valid], b[valid]]
            out.append((old, valid))
    return [(tensor(eye(x)), tensor(k.position(x[:, None], 0)[1]), tensor(valid)) for x, valid in out]


def history(inputs, z):
    base = support(inputs, z)("joint")
    obs = snapshots(z)
    a, b = np.indices((5, 5)).reshape(2, -1)
    src = np.r_[a, b + 5]
    dst = np.r_[b + 5, a]

    def one(pose, heading, target):
        delta = pose[torch.arange(len(z["r"]), device="cuda")[:, None], target] - pose[:, src]
        delta[:, :, 2] -= 12
        dist = delta.norm(dim=2).clamp(min=1)
        cosine = (heading[:, src] * delta).sum(-1) / dist
        err = torch.acos(cosine.clamp(-1, 1)) * (180 / np.pi)
        return torch.stack([torch.exp(-err / 25), torch.exp(-err / 5), torch.exp(-dist / 700)], -1)

    def make(name):
        target = tensor(rotate(z["live"])[:, dst]) if name == "wrong" else tensor(dst)[None, :]
        p, h, _ = obs[0]
        now = one(p, h, target)
        parts = [now]
        for old, face, valid in obs[:0:-1] if name == "reverse" else obs[1:]:
            then = one(old, face, target)
            fixed = one(old, h, target)
            turn = fixed - then
            move = now - fixed
            if name in ("still", "move", "blind"):
                turn.zero_()
            if name in ("still", "turn", "blind"):
                move.zero_()
            parts.extend([turn * valid[:, None, None], move * valid[:, None, None]])
        w = torch.cat(parts, -1)
        if name == "blind":
            w.zero_()
        if name == "narrow":
            w[:, :, ::3] = 0
        if name == "broad":
            w[:, :, 1::3] = 0
        return torch.cat([base, torch.cat(w.chunk(2, 1), 2) * (base[:, :, :1] > 0)], -1)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = history(inputs, z)
    a, b, *_, dead, fall = labels(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    rot = tensor((rotate(z["live"]) % 5).reshape(-1, 2, 5))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blind", "still", "remaining", "wrong", "move", "turn", "narrow", "broad", "reverse"):
            if split != "strict" and name in ("still", "wrong", "turn", "narrow", "broad", "reverse"):
                continue
            x = make(name)
            p = np.mean(
                [
                    train(x, y, tensor(a), tensor(b), tensor(fall.astype("f")), rot, tr, te, seed, "remaining")
                    for seed in (761, 762)
                ],
                0,
            )
            assert np.isfinite(p).all() and (p[:, :10].sum(1) < 1.00001).all()
            assert p[:, :10][~z["live"]].max() < 1e-6
            assert (p[:, 10:] <= p[:, :10] + 1e-6).all()
            save[split + "_" + name] = p
            print(
                split, name, round(time.monotonic() - start, 2), ((p[:, :10].sum(1) - (b > 0)) ** 2).mean(), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
