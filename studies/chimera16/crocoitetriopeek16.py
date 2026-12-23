"""Do nearby hypothetical sightlines add to static pair geometry?
Match parameter counts, shuffle between living returners, reverse motion."""

import numpy as np
from crocoitetriogap16 import EDGE, OLD, ROOT, K, R, V, development, fit, g, make, read, sample, torch
from crocoitetrioray16 import FILE as LINES

FILE = ROOT / "crocoitetriopeek-corners-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a = read()
    d = development()[0]
    with np.load(OLD) as f:
        r, j = f["r"], f["j"]
    with np.load(EDGE) as f:
        s, pair, slot, live = [f[k] for k in ("s", "pair", "slot", "live")]
    allowed = live[r[:, None], R[j]]
    selected = pair[r] == j
    x = make(z, a, r, j)("view")
    with np.load(LINES) as f:
        for key in ("s", "h"):
            np.testing.assert_array_equal(f[key], a[key])
        line = f["out"]
    hypothetical = line[r[:, None], R[j], K[j, None]]
    friend = line[r[:, None], R[j], V[j, None], 0]
    perm = np.broadcast_to(np.arange(4), allowed.shape).copy()
    for offset in (3, 2, 1):
        other = (np.arange(4) + offset) % 4
        perm = np.where(allowed & allowed[:, other], other, perm)
    current = hypothetical[:, :, 0]
    near = hypothetical[:, :, 1:3].any(2)
    far = hypothetical[:, :, 3:5].any(2)
    forward = hypothetical[:, :, 5]
    reverse = hypothetical[:, :, 6]

    def design(mode):
        f = reverse if mode == "reverse" else forward
        extra = np.stack([friend, current, near, far, f, friend & near, ~current & near, ~current & f], 2).astype("f")
        if mode == "side":
            extra[:, :, [4, 7]] = 0
        if mode == "ally":
            extra[:, :, 1:] = 0
        if mode == "zero":
            extra *= 0
        if mode == "wrong":
            extra = np.take_along_axis(extra, perm[:, :, None], axis=1)
        return np.concatenate([x, extra], 2)

    save = dict(r=r, j=j)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        train = tr[:, s[r]] & selected
        test = te[:, s[r]]
        for mode in ("peek", "zero", "wrong", "side", "ally", "reverse"):
            if split != "strict" and mode in ("ally", "side", "reverse"):
                continue
            p = fit(design(mode), allowed, slot[r], train, test, 441, 220)
            save[split + "_" + mode] = p[:, :4].copy()
            print(split, mode, p[selected, 4].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
