"""Forecast the next second of exchange outcomes, including delayed fights."""

import numpy as np
from crocoitebondscore16 import OUT
from crocoiteeuclasepathcast16 import ROOT, build_inputs, design, development, fit, g, sample, torch
from crocoitephenakiteroll16 import RAW

FILE = ROOT / "crocoiteeuclasepathexchange-local.npz"
NAMES = [
    "kill",
    "died",
    "loss",
    "secure",
    "traded",
    "fall",
    "late_kill",
    "late_fall",
    "hit",
    "contact",
    "delayed",
    "late_death",
    "turn",
    "new",
]


def outcomes(z, a):
    q, j, s, u = a["q"], a["j"], a["s"], a["u"]
    with np.load(RAW) as f:
        x = f["x"]
        start = x[q, 4 * j, u, 5]
        end = x[q, 4 * j + 8, u, 5]
    with np.load(OUT / "popfire-local.npz") as b:
        rnd, t, src, dst, gun, kind, hp = b["events"].T
    ref = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + z["t"][s[q]] + 32 * (j + 1)
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def lookup(k, actor, after=0):
        keys = np.sort((100 * rnd[k].astype(np.int64) + actor[k]) * 10**7 + t[k])
        return np.r_[keys, 10**18][np.searchsorted(keys, ref + after, "right")] - ref

    kill = lookup(legal & (kind == 1), src)
    hit = lookup(legal & (kind == 0) & (hp > 0), src)
    death = lookup((kind == 1) & (dst >= 0), dst)
    reply = lookup(legal & (kind == 1), dst, kill.clip(max=64))
    frag = kill <= 64
    traded = frag & (reply <= kill + 128)
    dead = death <= 64
    np.testing.assert_array_equal(dead, end == 0)
    late = a["lag"] > 32
    return np.c_[
        frag,
        dead,
        1 - end / start,
        frag & ~traded,
        traded,
        dead & ~frag,
        frag & late,
        dead & ~frag & late,
        hit <= 64,
        a["lag"] <= 64,
        late & (a["lag"] <= 64),
        dead & late,
        a["y"][:, [6, 7]],
    ].astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build_inputs(z)
    inputs = design(a, make)
    y = outcomes(z, a)
    a["y"] = y
    i = a["s"][a["q"]]
    xx = {k: inputs(k) for k in ("full", "quick", "none", "raw")}
    xx.update(wrong=make("wrong"), back=make("back"))
    print(y.sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            labels = y.copy()
            if mode == "direct":
                labels[:, 3:] = 0
            a[split + "_" + mode] = fit(x, labels, tr[:, i], te[:, i], 977, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
