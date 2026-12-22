"""Willowfin. First opposing firearm exchange for each player after a hit.

Use the exact Salal development clocks. The forecast is made at the
end of the original injury tick, including fatal wounds. Probe routes
from the impact frame with heading estimated from tick -16. Earlier
contact, or two opponents tied for first on the same tick, precludes
a delayed call. One player can be named by several others. The HP label
ignores multi-pellet duplicates. All events after impact are labels.
"""

import numpy as np
from history16 import OUT, development
from ulmusbank16 import REV, K, V
from ulmuscue16 import probe
from viburnumstart16 import FILE, START

BANK = OUT / "willowfinbank-local.npz"


def geometry(t):
    d = development()[0]
    frame = d.iloc[t["r"]].reset_index(drop=True)
    frame["seconds"] = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64
    z = dict(frame=frame, live=t["alive"][:, :, 0], x=t["pos"][:, :, [0, 0, 1, 2, 3]].transpose(0, 2, 1, 3))
    probe(z)
    return z["geom"][:, V, K]


def labels(t):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(t["r"])
    hit = np.full((n, 50), 999, dtype=np.int64)
    gun = hit.copy()
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    for b, (a, k) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, weapon, kind, hp = ev[a:k].T
        lag = tick - t["clock"][b]
        good = (lag > 0) & (lag <= 192) & (weapon > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        edge = 5 * t["order"][b, j] + t["order"][b, i] % 5
        for dest, flag in [(hit, (kind == 0) & (hp > 0)), (gun, kind == 1)]:
            use = good & flag
            np.minimum.at(dest[b], edge[use], lag[use])
    with np.load(START) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        np.testing.assert_array_equal(np.minimum(hit, 129), np.minimum(f["duel"][:, REV], 129))
        np.testing.assert_array_equal(gun <= 128, f["killer"][:, V] == K % 5)
    live = t["alive"][:, :, 0]
    assert (gun[gun < 999] == t["dt"][:, V][gun < 999]).all()
    for a in (gun, hit):
        assert not (a[~(live[:, V] & live[:, K])] < 999).any()

    def parse(x):
        clock = np.concatenate([x.reshape(n, 10, 5), x[:, REV].reshape(n, 10, 5)], 2)
        dt = clock.min(2)
        valid = (clock == dt[..., None]).sum(2) == 1
        tag = np.where(valid, clock.argmin(2), 10)
        print(
            "first", np.bincount(tag.ravel()), "late", (valid & (dt >= 64)).sum(), "ties", ((dt < 999) & ~valid).sum()
        )
        return dt, tag

    lag, role = parse(gun)
    touch, actor = parse(hit)
    death = t["dt"]
    end = gun.reshape(n, 10, 5)
    payer = end.argmin(2) + 5 * (1 - np.arange(10) // 5)
    made = (role >= 5) & (role < 10)
    traded = made & (death > lag) & (death <= np.minimum(lag + 128, 192)) & (end.min(2) == death)
    traded &= np.take_along_axis(death, payer, axis=1) > death
    fate = np.where(traded, 2, np.where(death <= 192, 1, 0))
    print("first kill endings", np.bincount(fate[made]))
    return dict(gun=gun, hit=hit, lag=lag, role=role, touch=touch, actor=actor, fate=fate)


def main():
    with np.load(FILE) as f:
        t = dict(f)
    data = dict(e=t["e"], r=t["r"], **labels(t), nav=geometry(t))
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in data.items():
                np.testing.assert_array_equal(v, f[k])
    else:
        np.savez(BANK, **data)


if __name__ == "__main__":
    main()
