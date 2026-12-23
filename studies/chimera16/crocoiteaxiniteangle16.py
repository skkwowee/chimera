"""Randomize orientation by actor and landmark. A fixed channel
permutation can be inverted by training and only checks optimization."""

import numpy as np
from crocoiteaxinitenet16 import GRID, ROOT, development, fit, g, inputs, sample, torch

FILE = ROOT / "crocoiteaxiniteangle-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a:
        s = a["s"][a["q"]]
        ix = a["index"]
        x = inputs(a, "local")
        rays = a["reach"]
        np.testing.assert_array_equal(x[:, 2:34], rays.reshape(len(s), 32))
        rng = np.random.default_rng(827)
        idx = (np.arange(16) + rng.integers(0, 16, size=(len(s), 1))) % 16
        random = np.take_along_axis(rays, idx[:, None], 2)
        from crocoitecostnet16 import rotate

        lookup = np.full((len(a["s"]), 9, 10), -1, int)
        lookup[a["q"], a["j"], a["u"]] = np.arange(len(s))
        lookup = lookup.reshape(-1, 10)
        perm = rotate(lookup >= 0)
        other = np.take_along_axis(lookup, perm, axis=1)[lookup >= 0]
        np.testing.assert_array_equal(a["q"][other], a["q"])
        alt = rays[other]
        y = np.eye(26, dtype="f")[a["label64"]]
        out = dict(ix=ix)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for name, v in (("local", rays), ("random", random), ("wrong", alt), ("bare", rays * 0)):
                x[:, 2:34] = v.reshape(len(s), 32)
                p = fit(x, y, tr[:, s], te[:, s], 827, True)
                out[split + "_" + name] = p[ix]
                print(split, name, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
