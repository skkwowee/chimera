"""Second seed, test cue ablations with navigation, and isolate the
movement objective from survival, combat and winner training losses."""

import numpy as np
from crocoitemarbleface16 import GRID, PATH, ROOT, ROUTE, build, development, fit, g, heading, orient, sample, torch

FILE = ROOT / "crocoitemarblefocus-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(ROUTE) as f, np.load(PATH) as path:
        out, design = build(z, d, b, f)
        s = out["s"]
        q, w = out["q"], out["w"]
        np.testing.assert_array_equal(path["s"][b["ix"]], s)
        dirs = path["direction"][b["ix"]]
        h = heading(z, s, dirs, b["live"], "face")
        extra = orient(h, q, w, b["dist"])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "none", "solo", "base", "special", "lean"):
                x = design(dict(lean="none", special="full", base="full").get(mode, mode))
                a = np.c_[x, extra * (mode != "base")].astype("f")
                y = out["y"][:, :4] if mode in ("special", "lean") else out["y"]
                out[split + "_" + mode] = fit(a, y, tr[:, s[q]], te[:, s[q]], 367, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
