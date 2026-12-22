"""Johannsenite. Separate roster strength from tactical gains.

Add live armor and count of poses above 2898 equipment value on
each side, as margins from the shooter's side. Test the same network
with just resources and these margins across the same living rivals.
This baseline still receives the live mask for pooling. Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from johannsenitenet16 import FILE as BASE
from johannsenitenet16 import ROOT, data, development, e, fit, g, k, tensor, torch

FILE = ROOT / "johannsenitegear-round-local.npz"


def strength(z):
    r, t, u, x, age, *_ = e.readings()
    key = (r * 10 + u) * 10**7 + t
    ix = np.searchsorted(key, (z["r"] * 10 + z["u"]) * 10**7 + z["t"])
    assert (np.diff(key) > 0).all()
    r, t, u, x, age = (v[ix] for v in (r, t, u, x, age))
    for v, name in zip((r, t, u), ("r", "t", "u"), strict=True):
        np.testing.assert_array_equal(v, z[name])
    dead = k.events()["dead"]
    probe = (r[:, None] * 100 + np.arange(10)) * 10**7 + t[:, None]
    j = np.searchsorted(dead, probe, side="right") - 1
    x[:, :, 5][(j >= 0) & (probe - dead[j.clip(0)] <= age[:, None])] = 0
    np.testing.assert_allclose(k.resources(u, x), z["core"])
    sign = np.where(u[:, None] // 5 == np.arange(10) // 5, 1, -1) * (x[:, :, 5] > 0)
    return np.c_[(sign * (x[:, :, 6] / 100).clip(0, 1)).sum(1), (sign * (x[:, :, 7] > 2898)).sum(1)]


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = data(d)
    extra = strength(z)
    with np.load(BASE) as f:
        for key in ("r", "u", "t", "win"):
            np.testing.assert_array_equal(z[key], f[key])
    margin = extra[:, None] * z["ok"][:, :, None]
    core = z["core"][:, None] * z["ok"][:, :, None]
    y = tensor(z["y"])
    w = tensor(z["win"].astype("f"))
    save = dict(r=z["r"], t=z["t"], u=z["u"], margin=extra)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for tag, v in (("compact", core), ("rich", x["real"]), ("team", x["support"])):
            features = dict(real=tensor(np.concatenate([v, margin], 2).astype("f")))
            p = np.mean([fit(features, y, w, tr, te, "direct", seed)["real"][:, -1] for seed in (461, 462)], 0)
            save[split + "_" + tag] = p
            print(split, tag, ((p - z["win"]) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
