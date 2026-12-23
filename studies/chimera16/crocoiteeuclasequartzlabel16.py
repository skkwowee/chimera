"""Fixed one-second follow-up from first incoming contact, labels only."""

import numpy as np
from crocoiteeuclasezirconlead16 import OUT, inputs, target
from crocoitefeednet16 import sample

FILE = OUT / "crocoiteeuclasequartzlabel-local.npz"


def main():
    b = inputs()
    z = sample()
    s = b["s"]
    early, late = target(b)
    active = early | late
    n, i, k = np.where(active)
    j = 5 * (1 - i // 5) + k
    r = z["r"][s[n]].astype(np.int64)
    t = z["t"][s[n]].astype(np.int64)
    lag = b["give"][n, i, k].astype(np.int64)
    start = t + lag
    with np.load(OUT / "popfire-local.npz") as f:
        rr, tt, src, dst, gun, kind, hp = f["events"].T
    ok = (
        np.isin(rr, r)
        & (gun == 1)
        & (src >= 0)
        & (dst >= 0)
        & (src // 5 != dst // 5)
        & (((kind == 0) & (hp > 0)) | (kind == 1))
    )
    stream = np.r_[np.sort((100 * rr[ok].astype(np.int64) + 10 * src[ok] + dst[ok]) * 10**7 + tt[ok]), 10**18]

    def lookup(left, right, after):
        clock = (100 * r[:, None] + 10 * left + right) * 10**7 + after[:, None]
        return stream[np.searchsorted(stream, clock, "right")] - clock

    np.testing.assert_array_equal(lookup(j[:, None], i[:, None], t)[:, 0], lag)
    own = lookup(i[:, None], j[:, None], start)[:, 0].clip(max=65)
    np.testing.assert_array_equal(own, (b["take"][n, i, k] - lag).clip(max=65))
    mates = i[:, None] // 5 * 5 + (i[:, None] + np.arange(1, 5)) % 5
    first = lookup(mates, j[:, None], start)
    prev = lookup(mates, j[:, None], t)
    prior = (prev <= lag[:, None]).any(1)
    same = (lookup(mates, j[:, None], start - 1) == 1).any(1)
    ally = first.min(1).clip(max=65)
    idx = mates[np.arange(len(i)), first.argmin(1)]
    fall = b["lag"][n, i].astype(np.int64) - lag
    lost = b["lag"][n, j].astype(np.int64) - lag
    assert (fall >= 0).all() and (lost >= 0).all()
    direct = b["y"][n, i, k] & (fall <= 64)
    traded = direct & (lost > fall) & (lost <= 64)
    helped = ally <= 64
    assert (helped[traded]).all()
    returned = own <= 64
    after = helped & (ally > fall)
    before = helped & (ally < fall)
    tie = helped & (ally == fall)
    print("late count, death, survives8, return, ally, prior, same, before, after, tie, traded")
    out = {"early": early, "late": late}
    for name, value in dict(
        immediate=fall == 0,
        window=fall > 8,
        reply=returned,
        help=helped,
        prior=prior,
        same=same,
        before=before,
        after=after,
        tie=tie,
        traded=traded,
        direct=direct,
        shooter=lost <= 64,
        clean=helped & ~prior,
        firstmate=idx,
        allylag=ally,
        ownlag=own,
        death=fall.clip(max=65),
        lost=lost.clip(max=65),
    ).items():
        v = np.zeros_like(active, dtype=value.dtype)
        v[n, i, k] = value
        out[name] = v
        if v.dtype == bool:
            print(name, (v & late).sum())
    assert ((out["before"] | out["after"] | out["tie"]) == out["help"]).all()
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
