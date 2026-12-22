"""Schefferite. Predict which of the five rivals will hurt the shooter.

At all Johannsenite development misses, use the same tactical supervision
and model width. Base blanks the new channels. Wall adds static rays
within the camera, Smoke filters those through smoke, Screen also filters
flashes. Track adds the preceding screen and transitions. Wrong cycles
all screen channels among living rivals at inference. Stale repeats
the previous view in place of the current estimate. Real uses Track
inputs but no tactical supervision. Replicate is another pair of seeds.
All are spectator estimates. Current and prior views are imperfect.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from johannsenitegear16 import strength
from johannsenitenet16 import ROOT, data, development, fit, g, tensor, torch
from schefferiterays16 import FILE as RAYS

FILE = ROOT / "schefferitenet-screen-local.npz"


def features(z):
    r, t, u, ok = (z[k] for k in ("r", "t", "u", "ok"))
    with np.load(RAYS) as f:
        allkey = (10 * f["r"] + f["u"]) * 10**7 + f["t"]
        ix = np.searchsorted(allkey, (10 * r + u) * 10**7 + t)
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k][ix], z[k])
        now = f["now"][ix]
        old = f["past"][ix]
        valid = f["valid"][ix]
        z["age"] = f["age"][ix]
    opp = 5 * (u[:, None] < 5) + np.arange(5)
    a = np.arange(len(u))[:, None]

    def describe(v):
        out = v[a, u[:, None], opp]
        inc = v[a, opp, u[:, None]]
        allies = v.sum(1)[a, opp] - out
        watched = v.sum(2)[a, opp] - inc
        cross = (v & v.swapaxes(1, 2)).sum(1)[a, opp] - (inc & out)
        return np.stack([out, inc, out & inc, allies, watched, cross, inc * (allies > 0)], 2).astype("f")

    current = describe(now[..., 4])
    past = describe(old)

    def track(h, p):
        z0 = np.broadcast_to(valid[:, None, None], h.shape)
        return np.concatenate([h, p, (h - p) * z0], 2)

    def single(h):
        return np.concatenate([h, np.zeros_like(h), np.zeros_like(h)], 2)

    rank = ok.cumsum(1) - 1
    perm = np.argsort(~ok, axis=1, kind="stable")[a, (rank - 1) % ok.sum(1, keepdims=True)]
    real = track(current, past)
    z.update(view=current, prior=past, valid=valid, wall=describe(now[..., 2]), smoke=describe(now[..., 3]))
    assert (current[:, :, :2] <= z["smoke"][:, :, :2]).all()
    assert (z["smoke"][:, :, :2] <= z["wall"][:, :, :2]).all()
    return dict(
        base=np.zeros_like(real),
        wall=single(z["wall"]),
        smoke=single(z["smoke"]),
        screen=single(current),
        track=real,
        wrong=real[a, perm],
        stale=track(np.where(valid[:, None, None], past, current), past),
    )


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = data(d)
    z["margin"] = strength(z)
    add = features(z)
    y = tensor(z["y"])
    w = tensor(z["win"].astype("f"))

    def design(k):
        extra = np.concatenate([add[k], np.broadcast_to(z["margin"][:, None], (*z["ok"].shape, 2))], 2)
        return tensor(np.concatenate([x["support"], extra * z["ok"][:, :, None]], 2).astype("f"))

    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        assert not (tr & te).any()
        for tag in ("base", "wall", "smoke", "screen", "track", "plain", "real", "replicate"):
            if split != "strict" and tag in ("wall", "smoke"):
                continue
            direct = tag in ("plain", "real", "replicate")
            name = ("base" if tag == "plain" else "track") if direct else tag
            v = dict(real=design(name))
            if tag == "track" and split == "strict":
                v.update(wrong=design("wrong"), stale=design("stale"))
            seeds = (463, 464) if tag == "replicate" else (461, 462)
            results = [fit(v, y, w, tr, te, "direct" if direct else "named", seed) for seed in seeds]
            for key in v:
                p = np.mean([b[key] for b in results], axis=0)
                np.testing.assert_allclose(p[:, :28].reshape(-1, 4, 7).sum(2), 1, atol=1e-6)
                z[split + "_" + (tag if key == "real" else key)] = p[:, -1] if direct else p
                print(
                    split,
                    tag,
                    key,
                    ((p[:, -1] - z["win"]) ** 2).mean(),
                    ((1 - p[:, 21] - (z["y"][:, 3] > 0).astype(float)) ** 2).mean(),
                    flush=True,
                )
    np.savez(FILE, **z)


if __name__ == "__main__":
    main()
