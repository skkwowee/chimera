"""Forecast each living player's first firearm-damage counterpart.
Index candidates by their within-team slot. No exchange=5, multi-enemy tie=6."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import k
from crocoitefrontten16 import FILE as TEN
from crocoitefrontten16 import OUT, sample
from crocoiteonairray16 import ROOT

FILE = ROOT.parent / "crocoiteroutedata-outcomes-local.npz"


def labels(z):
    with np.load(TEN) as f:
        s, i, j, q, w, y, live, view = [f[key] for key in ("s", "i", "j", "q", "w", "y", "live", "view")]
    opponent = np.arange(5) + 5 * (w[:, None] < 5)
    valid = live[q[:, None], opponent]
    ss = s[q]
    base = z["r"][ss, None].astype(np.int64) * 100
    end = np.minimum(128, np.minimum(z["remaining"][ss], z["plant"][ss] - z["t"][ss] - 1))
    log = np.r_[k.events()["pair"], 10**18]

    def lag(src, dst):
        clock = (base + 10 * src + dst) * 10**7 + z["t"][ss, None]
        offset = log[np.searchsorted(log, clock + 32, "right")] - clock
        return np.where(offset <= end[:, None], offset - 32, 999)

    give = lag(w[:, None], opponent)
    take = lag(opponent, w[:, None])
    delay = np.minimum(give, take)
    first = delay.min(1)
    hit = first < 999
    matches = (delay == first[:, None]) & hit[:, None]
    np.testing.assert_array_equal(hit, y[:, 8])
    assert not (matches & ~valid).any()
    assert valid.any(1).all()
    tie = matches.sum(1) > 1
    target = np.where(tie, 6, np.where(hit, delay.argmin(1), 5))
    key = np.where(i[q] // 5 == w // 5, j[q], i[q])
    outside = (w != i[q]) & (w != j[q])
    screened = ~view[q, w].any(1)
    return dict(
        s=s,
        q=q,
        w=w,
        i=i,
        j=j,
        opponent=opponent,
        valid=valid,
        delay=delay,
        first=first,
        target=target,
        key=key,
        outside=outside,
        screened=screened,
        give=give,
        take=take,
    )


def main():
    z = sample()
    a = labels(z)
    s, q, w, valid, target, key, outside, screened = [
        a[k] for k in ("s", "q", "w", "valid", "target", "key", "outside", "screened")
    ]
    np.savez(FILE, **a)
    rows = []
    for scope, mask in dict(
        all=w >= 0,
        duel=~outside,
        others=outside,
        hidden=outside & screened,
        choice=outside & screened & (valid.sum(1) > 1),
    ).items():
        j = np.flatnonzero(mask)
        rows.append(
            dict(
                scope=scope,
                n=len(j),
                rounds=len(np.unique(z["r"][s[q[j]]])),
                opponents=valid[j].sum(1).mean(),
                none=(target[j] == 5).sum(),
                tie=(target[j] == 6).sum(),
                unique=(target[j] < 5).sum(),
                original=(target[j] == key[j] % 5).sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteroutedata.csv", index=False)


if __name__ == "__main__":
    main()
