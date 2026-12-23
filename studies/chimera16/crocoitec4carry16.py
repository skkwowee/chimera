"""Preplant C4 access measured from observed impact inventory.
Missing inventory is distinct from no living carrier. No future pickups,
plant coordinates, or post-impact inventory used.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuylinear16 import models
from crocoitebuynet16 import FILE
from crocoitebuysite16 import approach, rotate, target
from crocoitescore16 import e


def inventory(z):
    with np.load(m.OUT / "deltagrid-local.npz") as t, np.load(m.OUT / "grovebomb-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(t[k], f[k])

        def tokens(v):
            return pd.MultiIndex.from_arrays([v[k] for k in ("r", "tick", "i", "j")])

        ids = tokens(t).get_indexer(tokens(z))
        ok = ids >= 0
        np.testing.assert_array_equal(t["live"][ids[ok]], z["x"][ok, 0, :, 5] > 0)
        take = np.zeros((len(ids), 5, 4), bool)
        for j, k in enumerate(("carry", "active", "zone", "old")):
            take[ok, :, j] = f[k][ids[ok], :5]
    assert take[:, :, 0].sum(1).max() <= 1
    return ok, take


def carrier(z):
    """Return matched rows and the five T slots carrying C4 at impact."""
    ok, v = inventory(z)
    return ok, v[:, :, 0]


def features(d, z):
    matched, v = inventory(z)
    live = z["live"]
    c4, active, zone, old = v.transpose(2, 0, 1)
    carried = c4 & live[:, :5]
    reaching = approach(d, dict(x=z["x"][:, [2, 2]], r=z["r"], live=live))[:, :5, :, 0]
    order = np.argsort(-reaching.sum(1), axis=1, kind="stable")
    reach = np.take_along_axis(reaching, order[:, None], axis=2)
    x = models(d, z)["clock"]
    peer = np.where(live[:, :5], rotate(live)[:, :5], np.arange(5))
    wrong = np.take_along_axis(carried, peer, axis=1) & live[:, :5]
    assert np.all(wrong.sum(1) == carried.sum(1))
    base = np.c_[x, matched, c4.any(1), carried.any(1)]

    def access(mask):
        w = (reach * mask[:, :, None]).sum(1)
        return np.c_[w, w**3]

    a = access(carried)
    flags = np.c_[active.any(1), zone.any(1), (zone & c4).any(1)]
    print(
        "matched, carrying, still live, rotated",
        matched.sum(),
        c4.sum(),
        carried.sum(),
        (wrong != carried).any(1).sum(),
    )
    return dict(
        clock=x,
        matched=base,
        carrier=np.c_[base, a],
        wrong=np.c_[base, access(wrong)],
        old=np.c_[base, access(old)],
        flags=np.c_[base, flags],
        full=np.c_[base, flags, a],
        flagwrong=np.c_[base, flags, access(wrong)],
    ), dict(observed=matched, rotatable=(wrong != carried).any(1), outside=matched & ~flags.any(1))


def main():
    d, z, bank = data(FILE)
    win = d.win.to_numpy()[z["r"]].astype(float)
    lag = target(z)
    plant = (lag <= 768).astype(float)
    delta = truth(z)[1]
    units = groups(z)
    arms, sub = features(d, z)
    for k, h in sub.items():
        units[k] = plans(z, h)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split + "_combined"][:, 10:21]
        scores = {}
        for key, x in arms.items():
            cost, direct = price(x, win, delta, cv)
            val = (cost * p).sum(1)
            prob = np.zeros(len(x))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x, tr)
                prob[te] = m.expit(st(x[te]) @ m.logistic(train, plant[tr], penalty=120))
            scores[key] = np.c_[val, prob, direct]
            for cut in (0.5, 0.8):
                ids = e.first_crossing(z, prob, cut)
                hit = ids[plant[ids] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design=key,
                        endpoint="plant",
                        cut=cut,
                        n=len(ids),
                        hits=len(hit),
                        forecast=prob[ids].mean(),
                        observed=len(hit) / len(ids),
                        median_s=np.median(lag[hit]) / 64,
                    )
                )
        y = np.c_[win, plant, win]
        for scope, (r, reduce) in units.items():
            err = {k: reduce((v - y) ** 2) for k, v in scores.items()}
            for ref in ("carrier", "full"):
                for key in (
                    ("clock", "matched", "wrong", "old")
                    if ref == "carrier"
                    else ("clock", "carrier", "flags", "flagwrong")
                ):
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "brier",
                        split,
                        scope,
                        key + "_vs_" + ref,
                        ["win", "plant", "direct"],
                        err[key],
                        err[ref],
                    )
            if scope == "round":
                print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4carry.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
