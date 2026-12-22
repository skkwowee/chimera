"""Bayberry. Refresh the C4 recovery forecast after half and one second.

Pool both training landmarks in the same development fold. Preserve the
original five-second deadline. Compare fresh and stale positions at +64
on the full named sequence. All controls know updated health, who remains
alive, drop history and the clock. The route tensor always uses impact
motion. No labels or later poses enter features. Stale uses original
poses, geometry and aim with current HP, equipment and action packets.
Freeze removes movement and changes of line from the refreshed poses.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from bayberrybank16 import CACHE
from bayberrynet16 import OUT, ROUTE, SEEDS, SPLITS, data, development, features, fit, splits, tensor

MAIN = ("fresh", "stale", "freeze")
TEST = ("still", "parallel", "noroute", "wrong", "old", "team", "nosound", "peer", "prior", "noactions")


def path(s, key):
    return OUT / f"bayberryupdate-{s}-{key}-local.npz"


def update():
    t, b = data()
    with np.load(CACHE) as f:
        v = dict(f)
    ids = v["ids"]
    t = {k: x[ids] for k, x in t.items()}
    b = {k: x[ids] for k, x in b.items()}
    np.testing.assert_array_equal(v["e"], t["e"])
    v["original"] = t["geom"][:, :4]
    v["pulses"] = t["signal"][:, :, :4]
    v["original"] *= v["live"][:, None, :, None, None] & v["live"][:, None, None, :, None]
    t.update({k: v[k] for k in ("live", "pos", "geom", "signal", "context")})
    b.update({k: v[k] for k in ("record", "target", "reach")})
    b["was"] = b["held"]
    b["held"] = np.zeros(len(ids), bool)
    return t, b, v


def args(t, b, v, route, key):
    if key == "stale":
        t = dict(t, pos=v["before"], geom=v["original"])
        b = dict(b, reach=v["stale"])
    if key == "freeze":
        t = dict(t, pos=t["pos"][:, :, [3, 3, 3, 3]], geom=t["geom"][:, [3, 3, 3, 3]])
        dist = b["reach"].copy()
        dist[:, :, :, 1] = dist[:, :, :, 0]
        b = dict(b, reach=dist)
    if key == "prior":
        t = dict(t, signal=v["pulses"])
    if key == "noactions":
        t = dict(t, signal=np.zeros_like(t["signal"]))
    x, z, live, hand, e = features(t, b, route, key)
    timing = tensor(np.c_[v["age"] / 64, b["was"]].astype("f"))
    return x, torch.cat([z, timing], -1), live, hand, e


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, b, v = update()
    y = tensor(v["y"])
    with np.load(ROUTE) as f:
        np.testing.assert_array_equal(f["e"][v["ids"]], t["e"])
        route = f["routes"][v["ids"]]
    print("hits", np.bincount((v["y"][:, 16] < 50).astype(int)), flush=True)
    d = development()[0]
    for s in (*SPLITS, "clean"):
        tr, te = splits(d, t, s)
        tr = tr & b["active"]
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            params = args(t, b, v, route, key)
            p = torch.stack([fit(params, y, (tr, te), key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -2.0e-6 and p.max() <= 1.000002
            np.testing.assert_allclose(p[:, :306].sum(1), 1, atol=2.0e-6)
            invalid = (~params[2] | params[3])[:, :5].cpu().numpy()
            assert not p[:, :255].reshape(-1, 5, 51)[invalid].any()
            assert (
                not p[:, :306]
                .reshape(-1, 6, 51)[:, :, :50]
                .reshape(-1, 6, 5, 5, 2)
                .transpose(0, 2, 1, 3, 4)[invalid]
                .any()
            )
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
