"""Construct censored labels for the first two opposing firearm kills in 5 s.

At every preplant clock retain the first and second gun deaths if
present, irrespective of non-firearm deaths. Split a same-tick first
and second over their admissible orders. For a tie for the last spot
keep the stable victim order and report a sensitivity without it.
All cutoffs and round boundaries are inherited from cascadepath16.
"""

import numpy as np
import pandas as pd
from cascadepath16 import labels
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts

# A gun casualty can no longer give or take a subsequent gun kill.
LEGAL = (J[:, None] != I) & (J[:, None] != J)
SECOND = np.nonzero(LEGAL)[1].reshape(50, 40)
SAME = I[:, None] == I[SECOND]
TRADE = I[:, None] == J[SECOND]
RUN = I[:, None] // 5 == I[SECOND] // 5
SPLIT = ~(SAME | TRADE)


def read():
    with np.load(OUT / "volleygrid-local.npz") as f:
        return dict(f)


def sequences(t):
    # Rows are weighted orders, with -1 standing for a missing link.
    n = len(t["r"])
    alt = t["alt"]
    idx = np.r_[np.arange(n), np.flatnonzero(alt)]
    w = 1 / (1 + alt[idx].astype(float))
    k = np.r_[t["k"], t["l"][alt]]
    l = np.r_[t["l"], t["k"][alt]]
    np.testing.assert_allclose(np.bincount(idx, w), 1)
    assert LEGAL[k[l >= 0], l[l >= 0]].all()
    return idx, w, k, l


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "edgeboard-local.npz") as f:
        r = f["r"]
        valid = f["valid"]
    y, m = labels(d, h, r)
    lead, time = m["lead"], m["time"]
    one = lead <= 320
    two = time <= 320
    i, v, j, b = m["pair"].T
    k = np.where(one, 5 * i + v % 5, -1)
    l = np.where(two, 5 * j + b % 5, -1)
    flip = two & ~LEGAL[k, l]
    assert (lead[flip] == time[flip]).all()
    k[flip], l[flip] = l[flip], k[flip]
    alt = two & (lead == time) & LEGAL[l, k]
    rows = np.arange(len(r))
    assert valid[rows[one], k[one]].all() and valid[rows[two], l[two]].all()
    assert LEGAL[k[two], l[two]].all()
    t = dict(r=r, lead=lead, time=time, k=k, l=l, alt=alt, last=m["tied"])
    idx, w, a, b = sequences(t)
    hit = a >= 0
    second = b >= 0
    edge = np.zeros((len(r), 50))
    np.add.at(edge, (idx[hit], a[hit]), w[hit])
    np.testing.assert_allclose(edge.sum(1), one)
    t["edge"] = edge
    np.testing.assert_array_equal(two & ~m["tied"] & (I[k] // 5 == I[l] // 5), y["run"])
    np.testing.assert_array_equal(two & ~m["tied"] & (I[k] == I[l]), y["repeat"])
    assert not (edge[~valid] > 0).any()
    np.savez(OUT / "volleygrid-local.npz", **t)
    won = d.win.to_numpy()[r]
    side = I[a] // 5
    other = I[b] // 5
    out = []
    for scope, keep in dict(all=r >= 0, core=r < n, extra=r >= n).items():
        for key, mask in dict(
            clocks=idx >= 0,
            none=~hit,
            one=hit & ~second,
            two=second,
            ambiguous=alt[idx],
            last=m["tied"][idx],
            single_t=hit & ~second & (side == 0),
            single_ct=hit & ~second & (side == 1),
            two_t=second & (side == 0) & (other == 0),
            two_ct=second & (side == 1) & (other == 1),
            counter=second & (side != other),
            trade=second & (I[a] == J[b]),
            other_fight=second & (I[a] != I[b]) & (I[a] != J[b]),
        ).items():
            msk = mask & keep[idx]
            s = idx[msk]
            mass = w[msk]
            out.append(
                dict(
                    scope=scope,
                    task=key,
                    clocks=mass.sum(),
                    rate=mass.sum() / keep.sum(),
                    t_win=mass @ won[s] / mass.sum() if mass.sum() else np.nan,
                    early=mass @ (lead[s] >= 64 if key != "none" else np.zeros(len(s), bool))
                    if key != "clocks"
                    else np.nan,
                )
            )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "volleygrid.csv", index=False)
    print(df.query("scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
