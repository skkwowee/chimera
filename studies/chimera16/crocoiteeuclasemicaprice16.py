"""Train-only prices for quiet vs balanced and early vs late gun exchanges."""

import numpy as np
from crocoiteeuclaselapisisolate16 import FILE as REF
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclasemicaswap16 import GRID, D, N, load
from crocoiteeuclasemicatime16 import FILE as TIME
from crocoiteeuclasemicatime16 import OUT, SPLITS

FILE = OUT / "crocoiteeuclasemicaprice-local.npz"
MODES = ("base", "volume", "active", "balanced", "quick", "slow", "time", "reverse", "slope", "trade", "early")


def features(mode):
    t = np.repeat(np.arange(5), 36)
    n = np.tile(N, 5)
    delta = np.tile(D, 5)
    quiet = n == 0
    tie = (delta == 0) & ~quiet
    early = (t < 2) & ~quiet
    parts = [delta]
    if mode not in ("base", "active", "balanced"):
        parts.append(n)
    if mode == "active":
        parts.append(~quiet)
    if mode in ("balanced", "trade"):
        parts.append(tie)
    if mode == "quick":
        parts.append(early)
    if mode == "slow":
        parts.append((t >= 2) & ~quiet)
    if mode == "time":
        parts.append((1.5 - t) * (~quiet))
    if mode == "slope":
        parts.append(delta * (1.5 - t))
    if mode == "early":
        parts.append(early * tie)
    if mode == "reverse":
        parts.append((t == 3) * tie)
    return np.stack(parts, 1) * 4.0


def main():
    b, z, d, plan = load()
    size = b["alive"].reshape(-1, 2, 5).sum(-1)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(-1)
    t = (np.where(b["alive"], b["lag"], 129).min(1) - 1) // 32
    np.testing.assert_array_equal(t == 4, lost.sum(1) == 0)
    label = t * 36 + lost @ np.array([6, 1])
    out = {}
    with np.load(TIME) as a, np.load(REF) as c:
        for split in SPLITS:
            key = split + "_"
            laws = {m: a[key + m].reshape(len(t), -1) for m in ("one", "four")}
            for name in MODES:
                design = features(name)
                prices = np.zeros((len(t), 180))
                for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                    xx, st = m.transform(b["state"], tr)
                    beta = m.logistic(np.c_[xx, design[label[tr]]], b["win"][tr], penalty=120)
                    prices[te] = m.expit(
                        (st(b["state"][te]) @ beta[: xx.shape[1]])[:, None] + design @ beta[xx.shape[1] :]
                    )
                if name in ("base", "volume"):
                    valid = (GRID[None] <= size[:, None]).all(-1)
                    np.testing.assert_allclose(prices[:, :36][valid], c[key + name + "_price"][valid], atol=1e-9)
                for mode, law in laws.items():
                    out[key + mode + "_" + name] = (law * prices).sum(1)
                print(split, name, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
