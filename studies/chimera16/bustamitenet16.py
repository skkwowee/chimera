"""Bustamite. Test projected lines across all ten players.

Development misses. Hold the architecture and seeds constant. Base
uses only current camera geometry, smoke and flash channels. Track
adds changes in smoke-adjusted camera lines at projected +16 and +32.
Duel restricts the changes to the focal pair. Team keeps only changes
with the other allies. Reverse refits backward motion. Wrong rotates
the changes among live rivals at test. Plain and Real predict win
directly from Base and Track. Replicate repeats Real on fresh seeds.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from bustamiterays16 import FILE as RAYS
from johannsenitegear16 import strength
from johannsenitenet16 import ROOT, data, development, fit, g, tensor, torch

FILE = ROOT / "bustamitenet-screen-local.npz"


def features(z):
    r, t, u, ok = (z[k] for k in ("r", "t", "u", "ok"))
    with np.load(RAYS) as f:
        allkey = (10 * f["r"] + f["u"]) * 10**7 + f["t"]
        ix = np.searchsorted(allkey, (10 * r + u) * 10**7 + t)
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k][ix], z[k])
        rays = f["rays"][ix]
        pose = f["pose"][ix]
        z["valid"] = f["valid"][ix]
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

    wall = describe(rays[:, :, :, 0, 0] & rays[:, :, :, 0, 2])

    def camera(j):
        return rays[:, :, :, j, 1] & rays[:, :, :, j, 2]

    cur = describe(camera(0))
    flash = describe(camera(0) & (pose[:, :, 14, None] <= 0))
    base = np.concatenate([wall, wall - cur, cur - flash], 2)

    def delta(i):
        return np.concatenate([describe(camera(j)) - cur for j in (i, i + 1)], 2)

    move = delta(1)
    back = delta(3)
    rank = ok.cumsum(1) - 1
    perm = np.argsort(~ok, axis=1, kind="stable")[a, (rank - 1) % ok.sum(1, keepdims=True)]
    z.update(view=cur, wall=wall, flash=flash, forecast=move)
    assert not move[~z["valid"]].any()

    def stack(v):
        return np.concatenate([base, v], 2)

    duel = np.arange(14) % 7 < 3
    return dict(
        base=stack(move * 0),
        duel=stack(move * duel),
        team=stack(move * ~duel),
        track=stack(move),
        wrong=stack(move[a, perm]),
        reverse=stack(back),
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
        for tag in ("base", "duel", "team", "reverse", "track", "plain", "real", "replicate"):
            if split != "strict" and tag in ("duel", "team", "reverse"):
                continue
            direct = tag in ("plain", "real", "replicate")
            name = ("base" if tag == "plain" else "track") if direct else tag
            v = dict(real=design(name))
            if tag == "track" and split == "strict":
                v.update(wrong=design("wrong"))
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
