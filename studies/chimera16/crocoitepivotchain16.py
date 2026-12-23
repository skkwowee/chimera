"""Competing outcomes for every living ally. Distinguish exact revenge
from firearm damage before and after the victim dies."""

import numpy as np
from crocoitemapscore16 import m
from crocoitemapsitenet16 import cohort
from crocoitepivottransfer16 import ROOT, build, development, fit, g, sample, tensor, torch
from crocoitepulseally16 import prepare
from crocoiterolealert16 import k

FILE = ROOT / "crocoitepivotchain-fate-local.npz"


def labels(z, w):
    _, masks, _ = prepare(z)
    row, u = np.where(masks["all"])
    use = cohort(z)[row]
    np.testing.assert_array_equal(row[use], w)
    u = u[use]
    i, j = z["i"][w], z["j"][w]
    base = 100 * z["r"][w].astype(np.int64)
    log = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, dst, gun, kind, _ = f["events"].T
        ok = (kind == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        log["finish"] = np.sort((100 * rr[ok].astype(np.int64) + 10 * src[ok] + dst[ok]) * 10**7 + t[ok])
    end = np.minimum.reduce([np.full(len(w), 256), z["remaining"][w], z["plant"][w] - z["t"][w] - 1])

    def first(kind, ids):
        start = (base + ids) * 10**7 + z["t"][w]
        v = log[kind]
        lag = np.append(v, 10**17)[np.searchsorted(v, start + 17)] - start
        return np.where(lag <= end, lag, np.inf)

    hit = first("pair", 10 * u + i)
    death = first("dead", j)
    trade = (first("finish", 10 * i + j) < first("finish", 10 * u + i)) & np.isfinite(first("finish", 10 * u + i))
    return np.where(trade, 0, np.where(hit < death, 1, np.where(np.isfinite(hit), 2, 3)))


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, y, take, masks = build(z)
    target = labels(z, w)
    print(np.bincount(target), np.bincount(target[take]), flush=True)
    label = tensor((2 * target + (target == 0)).astype(np.int64))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "wrong", "sequence", "stale", "mute", "blind", "hidden", "direct"):
            x = xx.get(mode, xx["full"]).astype("f")
            train = tr[:, w] & masks.get(mode, masks["all"])
            p = np.mean([fit(x, label, train, te[:, w], s, mode)[take] for s in (321, 322, 323)], 0)
            b[split + "_" + mode] = p[:, 4:] if mode == "direct" else p[:, :4]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
