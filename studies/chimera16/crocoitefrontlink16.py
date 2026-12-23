"""For a player outside the original fight, separate firearm damage
involving the opponent in that pair from any other engagement."""

import numpy as np
from crocoiteflashten16 import k
from crocoitefrontten16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitefrontlink-pair-local.npz"


def times(z, a):
    q, w = a["q"], a["w"]
    i, j = a["i"][q], a["j"][q]
    s = a["s"][q]
    p = np.where(i // 5 == w // 5, j, i)
    log = k.events()
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))

    def lag(key, id):
        clock = (100 * z["r"][s].astype(np.int64) + id) * 10**7 + z["t"][s]
        event = np.r_[log[key], 10**18]
        delay = event[np.searchsorted(event, clock + 32, "right")] - clock
        return np.where(delay <= end, delay - 32, 999)

    contact = np.minimum(lag("give", w), lag("take", w))
    pair = np.minimum(lag("pair", 10 * w + p), lag("pair", 10 * p + w))
    assert (pair >= contact).all()
    return p, contact, pair


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    p, contact, pair = times(z, a)
    s = a["s"][a["q"]]
    y = np.c_[a["y"], pair < 999, (pair == contact) & (contact < 999), contact < pair].astype("f")
    bank = dict(s=s, p=p, contact=contact, pair=pair, w=a["w"])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "reverse"):
            x = make(mode)
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (521, 522)], 0)
            bank[split + "_" + mode] = pred[:, 8:]
            print(split, mode, pred.mean(0)[-3:], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
