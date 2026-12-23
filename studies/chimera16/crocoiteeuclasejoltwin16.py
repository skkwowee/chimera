"""Price the net distribution of legal paths and compare independent player survival."""

import numpy as np
import pandas as pd
from crocoiteeuclaseemberprice16 import mass
from crocoiteeuclaseembersequence16 import OUT, drift, load_data, losses, m, score, shift, units
from crocoiteeuclasefoampath16 import store as foam
from crocoiteeuclasefoamtime16 import ember
from crocoiteeuclasejoltside16 import SPLITS, V, load, store

GRID = np.arange(-5, 6)
SIDE = np.array([0, -1, 1, 0, -2, 0, -2, 0, 2, 0, 2])


def laws(net, k, bank, vol, i, j, n):
    yield "ridge", mass(i, j, bank["192_" + k + "response"][:, 2], n)
    independent = mass(i, j, vol["192_" + k + "total"][:, 2], n)
    yield "ember", independent
    for name in (
        "inlet",
        "responseSide",
        "contextSide",
        "stock_pool",
        "guard_roundHalf",
        "guard_kill",
        "guard_pool",
        "guard_round",
        "link_round",
    ):
        key = k + name + "_"
        path = net[key + "law"] @ np.eye(11)[5 + SIDE]
        risk = ((net[key + "first"] + net[key + "second"]) @ np.eye(10)[V])[i, j]
        free = mass(i, j, risk, n)
        np.testing.assert_allclose(path @ GRID, free @ GRID, atol=1e-8)
        yield name, path
        yield name + "Free", free
        yield name + "Mix", 0.5 * (path + independent)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    s, _ = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    y = b["win"]
    with (
        np.load(store("roll")) as net,
        np.load(drift("slot")) as bank,
        np.load(drift("clock")) as c,
        np.load(ember("volume")) as vol,
        np.load(drift("ablate")) as anchor,
        np.load(foam("roster")) as roster,
    ):
        i, j = bank["192_row"], bank["192_slot"]
        delta = c["192_net"][:, 1]
        for split in SPLITS:
            price = np.zeros((len(y), 11))
            for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                train = tr & keep
                x, st = m.transform(s, train)
                w = m.logistic(np.c_[x, 4 * delta[train]], y[train], penalty=120)
                price[te] = m.expit((st(s[te]) @ w[:-1])[:, None] + 4 * GRID * w[-1])
            k = split + "_"
            base = anchor["192_" + k + "flags"]
            shape = roster["192_" + k + "shape"]
            vals = {}
            for name, p in laws(net, k, bank, vol, i, j, len(y)):
                priced = (price * p).sum(1)
                if name == "ridge":
                    ref = priced
                q = shift(base, priced, ref, 1)
                h = shift(shape, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - (delta[:, None] == GRID)) ** 2).sum(1),
                    (p @ GRID - delta) ** 2,
                    (priced - y) ** 2,
                    losses(y, q),
                    losses(y, h),
                ]
            for refname in ("inlet", "guard_roundHalf", "ridge"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "value",
                    vals,
                    ["count", "net", "raw", "win", "log", "shape", "shapelog"],
                    refname,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejoltwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
