"""Clinozoisite. Refit direct and count prices with the same inventories.

Spectator only. All nonfatal injury clocks in development. Hold roster
counts fixed, vary present inventory, action and objective controls in
the price. Actual future counts enter only training rows. C4 access is
estimated using routes from the current carrier to either site.
"""

import numpy as np
import pandas as pd
from andalusiteprice16 import OUT, bootstrap, common, development, load, prices, subset, transfer
from clinozoisitenet16 import SPLITS, align, path
from tourmaliniteprice16 import team


def designs(z):
    with np.load(OUT / "ripplekit-local.npz") as f:
        idx = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        ok = ~idx.duplicated()
        k = idx[ok].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"]]))
        assert k.min() >= 0
        bag = f["kit"][np.flatnonzero(ok)[k]]
    assert not bag[~z["ten_live"]].any()
    a = align(z)
    carrier = bag[:, :, 0] > 0
    near = z["access"][:, 2, :, :, 0].max(2)

    def totals(v):
        return np.concatenate([(v * m[:, :, None]).sum(1) for m in team(z)], 1)

    obj = np.c_[
        carrier.any(1),
        (carrier * near).sum(1),
        (carrier * z["data"][:, :, 0]).sum(1),
        (carrier * near).sum(1) * z["data"][:, 0, -2],
        (near * bag[:, :, 10]).max(1),
        (bag[:, :, 10] > 0).any(1),
    ]
    guns = np.stack(
        [a["loaded"], a["wait"] > 8, a["wait"] > 32, a["extra"][:, :, 18], bag[:, :, 12] == 4, bag[:, :, 12] == 5], 2
    )
    x = common(z)
    goods = np.c_[x, totals(bag[:, :, 1:12]), obj]
    activity = np.c_[goods, totals(guns), a["match"], totals(z["data"][:, :, 42:66].reshape(len(x), 10, 6, 4).sum(3))]
    return dict(ledger=x, inventory=goods, activity=activity)


def main():
    z = transfer(load())
    m = z["age"] == 0
    t = subset(z, m)
    inputs = designs(t)
    y = t["win"].astype(float)
    stat = bootstrap(development()[0], t["r"])
    rows = []
    for s in SPLITS:
        with np.load(path(s, "ready")) as f:
            np.testing.assert_array_equal(t["r"], f["r"][m])
            q = f["q"][m].astype(float)
        for design, x in inputs.items():
            direct, rate = prices(t, s, x)
            p = rate(q)
            if design == "ledger":
                ledger = p
            for k, v in dict(direct=direct, ledger=ledger).items():
                a, b = (p - y) ** 2, (v - y) ** 2
                rows.append(dict(split=s, design=design, ref=k, n=len(y), score=a.mean(), base=b.mean(), **stat(b - a)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clinozoisiteprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
