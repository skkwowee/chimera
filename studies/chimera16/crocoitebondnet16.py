"""Conditional death risks with and without the original killer's death.
Test shots always receive both forecasts. No true outcome enters inputs."""

import numpy as np
from crocoitefeedten16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitebondnet-conditional-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    q, w, y = a["q"], a["w"], a["y"]
    iskill = w == a["p"][q]
    eligible = ~iskill
    s = np.unique(q)
    np.testing.assert_array_equal(q[iskill], s)
    flag = np.zeros(len(a["p"]), bool)
    flag[s] = y[iskill, 0] > 0
    early = np.zeros_like(flag)
    early[s] = y[iskill, 1] > 0
    print(len(s), flag.sum(), early.sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "static", "early", "mute", "direct", "plain"):
            if split != "strict" and mode in ("mute", "plain"):
                continue
            x = make(mode)
            target = y if mode != "direct" else y[:, :1]
            pred = []
            for yes in (False, True):
                use = eligible & ((early if mode == "early" else flag)[q] == yes)
                pred.append(fit(x, target, tr[:, q] & use, te[:, q], 374, True).sum(0))
            a[split + "_" + mode] = np.stack(pred, axis=1)
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
