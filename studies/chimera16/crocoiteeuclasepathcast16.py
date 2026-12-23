"""Disentangle clearance, angular updates and recent speed."""

import numpy as np
from crocoiteeuclasepathnet16 import RAYS, ROOT, build_inputs, development, fit, g, sample, torch
from crocoiteeuclasepathwall16 import FILE as WALL

FILE = ROOT / "crocoiteeuclasepathcast-local.npz"


def design(a, make):
    with np.load(WALL) as w, np.load(RAYS) as f:
        for v in ("s", "q", "j"):
            np.testing.assert_array_equal(w[v], f[v])
        np.testing.assert_array_equal(w["line"][:, 0], f["line"][:, 0])
        line = w["line"]
        angle = w["angle"]
        keys = f["q"] * 4 + f["j"]
        k = np.searchsorted(keys, a["q"] * 4 + a["j"])
        ready = f["now"][:, :, 14] <= 0
        stopped = w["stopped"]
    u = a["u"]
    base = make("none")[:, :-33]

    def block(h, mode):
        ray = line[:, h]
        gaze = angle[:, 0 if mode == "fixed" else h]
        sight = ray & (gaze <= 45) & ready[:, :, None]
        aim = ray * np.exp(-gaze / 15) * ready[:, :, None]
        cols = []
        for v in (ray, sight, aim):
            cols.extend([v[k, u].max(1), v[k, :, u].max(1)])
        cols.extend([sight[k, u].sum(1), sight[k, :, u].sum(1), (sight[k, u] & sight[k, :, u]).sum(1)])
        help_count = sight.sum(1)[k] - sight[k, u]
        cols.extend([(help_count * sight[k, u]).sum(1), (help_count * sight[k, :, u]).sum(1)])
        return np.column_stack(cols).astype("f")

    def features(mode):
        use = {"quick": [4, 5, 6], "slow": [7, 8, 9], "freeze": [0, 0, 0]}.get(mode, [1, 2, 3])
        x = np.column_stack([block(h, mode) for h in use])
        if mode in ("raw", "none"):
            x = make("full" if mode == "raw" else "none")[:, -33:]
        return np.c_[base, x]

    a["blocked"] = stopped[k, 0, 2, u]
    return features


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build_inputs(z)
    inputs = design(a, make)
    i = a["s"][a["q"]]
    xx = {k: inputs(k) for k in ("full", "quick", "slow", "fixed", "freeze", "raw", "none")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in xx.items():
            a[split + "_" + mode] = fit(x, a["y"], tr[:, i], te[:, i], 967, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
