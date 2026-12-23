"""Separate recent footsteps from gunfire with damage and motion held
fixed. Last four seven-column blocks are shot, step, take and give."""

import numpy as np
from crocoiteescrowten16 import FILE as TEN
from crocoiteescrowten16 import ROOT, development, g, prepare, sample, torch, train

FILE = ROOT / "crocoiteescrowcue-events-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    r = a["s"][a["q"]]
    x = design("full")
    mute = x.copy()
    mute[:, -28:-14] = 0
    np.testing.assert_array_equal(mute, design("mute"))
    with np.load(TEN) as f:
        for key, v in a.items():
            np.testing.assert_array_equal(v, f[key])
    q, v = a["q"], a["v"]
    _, j, b, n = np.unique(q * 2 + v // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = j[b] + (np.arange(len(v)) - j[b] + 1) % n[b]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("shot", "step", "damage", "misplace", "own"):
            if mode == "own" and split != "strict":
                continue
            mat = x.copy()
            if mode == "shot":
                mat[:, -28:-21] = 0
            if mode == "step":
                mat[:, -21:-14] = 0
            if mode == "damage":
                mat[:, -14:] = 0
            if mode == "misplace":
                mat[:, -28:-14] = x[peer, -28:-14]
            if mode == "own":
                mat[:, -26:-21] = 0
                mat[:, -19:-14] = 0
            p = train(mat, a["y"], tr[:, r], te[:, r])
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
