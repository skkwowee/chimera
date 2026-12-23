"""Train each live edge on pair involvement, order and exact gun kills.
Pool all five edges only after prediction. Intervening other fights can
make first-counterpart and any-pair labels disagree."""

import numpy as np
from crocoitefrontten16 import OUT, fit
from crocoiteroutenet16 import ROOT, development, g, prepare, sample, torch

FILE = ROOT / "crocoiterouteedge-combat-local.npz"
NAMES = ["first", "pair", "quick", "give", "take", "dealt", "lost", "kill", "dead", "avenged", "traded"]


def data(z):
    a, make = prepare(z)
    ix, k = np.where(a["valid"])
    s = a["s"][a["q"][ix]]
    w = a["w"][ix]
    p = a["opponent"][ix, k]
    lag = a["delay"][ix, k]
    give = a["give"][ix, k]
    take = a["take"][ix, k]
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    keys = (100 * r[valid].astype(np.int64) + dst[valid]) * 10**7 + t[valid]
    order = np.argsort(keys)
    keys = np.r_[keys[order], 10**18]
    shooters = np.r_[src[valid][order], -1]
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))

    def death(l):
        clock = (100 * z["r"][s].astype(np.int64) + l) * 10**7 + z["t"][s]
        j = np.searchsorted(keys, clock + 32, "right")
        time = keys[j] - clock
        return np.where(time <= end, time, 999), shooters[j]

    mine, one = death(w)
    their, two = death(p)
    kill = (their < 999) & (two == w)
    dead = (mine < 999) & (one == p)
    # The exact killer must then die to an opponent in the same window.
    traded = dead & (mine < their) & (their < 999)
    trade = kill & (their < mine) & (mine < 999)
    y = np.c_[
        a["target"][ix] == k,
        lag < 999,
        lag <= 32,
        give < 999,
        take < 999,
        give < take,
        take < give,
        kill,
        dead,
        traded,
        trade,
    ].astype("f")

    def design(mode):
        x = make(mode)
        # Rival evidence excludes the currently predicted edge.
        feat = x[:, :, [1, 3, 5, 6, 7, 15, 16, 17, 21, 23]]
        rivals = np.where(a["valid"][:, :, None], feat, -1)
        best = rivals.max(1)
        second = np.partition(rivals, 3, axis=1)[:, 3, :]
        other = np.where(feat[ix, k] == best[ix], second[ix], best[ix]).clip(0)
        return np.c_[x[ix, k], other * (mode != "isolate")].astype("f")

    return dict(ix=ix, k=k, s=s, w=w, p=p, y=y), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "mute", "isolate", "direct"):
            if split != "strict" and mode in ("isolate", "direct"):
                continue
            x = make(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            pred = fit(x, y, tr[:, s], te[:, s], 457, True).sum(0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
