"""How much of the update is active reorientation versus translation?
Use both current poses, rewind only the facing angles to +32, then
substitute teammates' yaw/pitch changes or reverse the true change."""

import numpy as np
from crocoitedenseboard16 import FILE as BOARD
from crocoitedensescene16 import FILE as SCENE
from crocoitepreaimphys16 import ROOT, at, development, fit, g, miss, sample, torch

FILE = ROOT / "crocoitedenseturn-bearing-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(BOARD) as f, np.load(SCENE) as b:
        a = {k: f[k] for k in ("s", "w", "p", "v", "h", "y", "give", "take")}
        s, w, p, y = [a[k] for k in ("s", "w", "p", "y")]
        x = b["x"]
        old = at(z, 32)[s]
        fresh = f["fresh"]
        core = np.c_[fresh[:, :14], fresh[:, 18:27], fresh[:, 31:], f["allies"], f["projection"]]
    idx = np.arange(len(s))

    def facing(k, l):
        near = (np.arange(10) // 5 == k[:, None] // 5) & (np.arange(10) != k[:, None]) & (x[:, :, 5] > 0)
        dist = np.linalg.norm(x[:, :, :3] - x[idx, k, None, :3], axis=2)
        peer = np.where(near, dist, np.inf).argmin(1)
        change = (x[:, :, 3:5] - old[:, :, 3:5] + 180) % 360 - 180
        offset = change[idx, k]
        fake = np.where(near.any(1)[:, None], change[idx, peer], 0)

        def calc(delta):
            return miss(x[idx, k], x[idx, l], 0, delta)

        return dict(
            full=calc(0), rewind=calc(-offset), peer=calc(fake - offset), reverse=calc(-2 * offset), none=calc(0) * 0
        )

    one = facing(w, p)
    two = facing(p, w)
    np.testing.assert_array_equal(one["full"], fresh[:, 14:18])
    np.testing.assert_array_equal(two["full"], fresh[:, 27:31])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "rewind", "peer", "reverse", "none", "actor", "enemy"):
            if split != "strict" and mode in ("actor", "enemy", "reverse"):
                continue
            i, j = {"actor": ("rewind", "full"), "enemy": ("full", "rewind")}.get(mode, (mode, mode))
            mat = np.c_[core, one[i], two[j]].astype("f")
            pred = np.mean([fit(mat, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (320, 321)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:2], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
