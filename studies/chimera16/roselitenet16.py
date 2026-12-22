"""Roselite. Can fine crosshair placement explain the next two seconds?
Use the last development pose at each miss. Compare angle to a crouch-
adjusted head and torso proxy with yaw only, and angular error scaled
by distance. This is not hitbox tracing. Wrong rotates added alignment
among living targets. Existing pair, timing and support inputs stay fixed.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import RAYS, k
from crocidolitevalue16 import rotate
from scoroditevalue16 import eye
from seranditecover16 import support
from seranditenet16 import ROOT, development, fit, g, outcomes, prepare, tensor, torch

FILE = ROOT / "roselitenet-aim-local.npz"


def positions(z):
    with np.load(RAYS) as f:
        ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (z["r"] * 10 + z["u"]) * 10**7 + z["t"])
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key][ix], z[key])
        pose = f["pose"][ix]
    return eye(pose), k.position(pose[:, None], 0)[1]


def features(inputs, z):
    base = support(inputs, z)("joint")
    pos, face = map(tensor, positions(z))
    a, b = np.indices((5, 5)).reshape(2, -1)
    src = np.r_[a, b + 5]
    dst = np.r_[b + 5, a]
    view = face[:, src]

    def angle(delta, v):
        dist = delta.norm(dim=-1).clamp(min=1)
        cosine = (v * delta).sum(-1) / dist
        return torch.acos(cosine.clamp(-1, 1)), dist

    def make(name):
        target = tensor(rotate(z["live"])[:, dst]) if name == "wrong" else tensor(dst)[None, :]
        delta = pos[torch.arange(len(pos), device="cuda")[:, None], target] - pos[:, src]
        out = []
        for h, r in ((0, 5), (16, 10)):
            q = delta.clone()
            q[:, :, 2] -= h
            v = view
            if name == "yaw":
                q = q[:, :, :2]
                v = torch.nn.functional.normalize(view[:, :, :2], dim=-1)
            err, dist = angle(q, v)
            fixed = err * (180 / np.pi)
            size = err * dist / r
            for value in (fixed, size):
                out.extend([torch.exp(-value), torch.exp(-value / 3)])
        w = torch.stack(out, 2)
        if name == "blind":
            w.zero_()
        if name == "angle":
            w[:, :, [2, 3, 6, 7]] = 0
        if name == "size":
            w[:, :, [0, 1, 4, 5]] = 0
        return torch.cat([base, torch.cat(w.chunk(2, 1), 2) * (base[:, :, :1] > 0)], 2)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = features(inputs, z)
    first, dead = outcomes(z, 128)
    z["labels"][:, :, 3] = dead
    y = tensor(z["labels"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blind", "yaw", "angle", "size", "both", "wrong"):
            if split != "strict" and name in ("size", "wrong"):
                continue
            x = make(name)
            p = np.mean([fit(x, y, tensor(first), tr, te, seed, "chain") for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=1e-6)
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, :11] - np.eye(11)[first]) ** 2).sum(1).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
