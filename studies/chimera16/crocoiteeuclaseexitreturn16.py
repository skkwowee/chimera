"""For each living rival, estimate who first hurts the actor after their first kill.
Fit conditional on a kill in training. No victim identity at inference."""

import numpy as np
from crocoitebondscore16 import OUT
from crocoiteeuclaseexitnet16 import GRID, ROOT, development, g, sample, torch, transform
from crocoitephenakiteroll16 import fit

FILE = ROOT / "crocoiteeuclaseexitreturn-local.npz"
NAMES = ["hurt32", "hurt64", "hurt128", "die64", "die128"]


def outcome(a, z):
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, t, src, dst, gun, kind, hp = f["events"].T
    q = a["s"][a["q"]]
    u = a["u"]
    clock = (100 * z["r"][q].astype(np.int64) + u) * 10**7 + z["t"][q] + 32 * (a["j"] + 1)
    kill = a["kill"]
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    y = []
    for event, ends in ((((kind == 0) & (hp > 0)) | (kind == 1), (32, 64, 128)), (kind == 1, (64, 128))):
        idx = np.flatnonzero(legal & event)
        keys = (rnd[idx].astype(np.int64) * 100 + dst[idx]) * 10**7 + t[idx]
        order = np.argsort(keys, kind="stable")
        after = clock + kill.clip(max=64)
        pos = np.searchsorted(keys[order], after, "right")
        lag = np.r_[keys[order], 10**18][pos] - after
        who = np.r_[src[idx[order]], -1][pos]
        for h in ends:
            y.append((a["v"] == who[:, None]) & ((kill <= 64) & (lag <= h))[:, None])
    label = np.stack(y, 2)
    assert not label[~a["live"]].any()
    np.testing.assert_array_equal(label[:, :, 4].any(1), a["y"][:, 6])
    return label.astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a:
        y = outcome(a, z)
        i, h = np.where(a["live"])
        keep = a["kill"][i] <= 64
        idx = a["s"][a["q"][i]]
        print(y.sum((0, 1)), flush=True)
        out = dict(i=i, h=h, y=y[i, h])
        xx = {k: transform(a, k)[i, h] for k in ("full", "freeze", "wrong", "mute", "solo")}
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode, x in xx.items():
                out[split + "_" + mode] = fit(x, out["y"], tr[:, idx] & keep, te[:, idx], 781, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
