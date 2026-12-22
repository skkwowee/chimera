"""Monazite. Can a spectator name a later casualty after an injury?

First qualifying call per round. Predict any death in ticks 80 to
128, or a gun death in ticks 49 to 79. Other intervals are misses,
including earlier deaths. The selected player may already be engaged.
Use the same roster and cutoff as Bastnasite. All ten slots and
through-injury gun information only. Subsequent gunfire, death,
trade and round result are labels. All development spectators.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, bank, read, v
from bastnasitebay16 import path as bay
from bastnasiteclock16 import path as old
from monazitenet16 import features, path
from monazitenet16 import read as kit


def shot(t):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 2] >= 0) & (ev[:, 4] == 1) & (ev[:, 5] == 2)]
    a, b = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    result = np.full(t["live"].shape, 999)
    for r, (lo, hi) in enumerate(zip(a, b, strict=True)):
        tick, slot = ev[lo:hi, 1:3].T
        dt = tick - t["clock"][r]
        keep = (dt > 0) & (dt <= 128)
        np.minimum.at(result[r], t["order"][r, slot[keep]], dt[keep])
    return result


def mass(p):
    wide = p["time"].sum(2)
    late = (p["death"] - p["early"]).clip(0, 1)
    other = (p["early"] - wide.sum(2)).clip(0, 1)
    q = np.concatenate([wide, other[..., None], late[..., None]], 2)
    np.testing.assert_allclose(q.sum(2), p["death"], atol=2e-5)
    return q


def calls():
    z = bank()
    t = z["t"]
    p = read(z, "strict", "timer", path)
    ref = read(z, "strict", "integrate", old)
    raw, names = kit(t)
    z["wait"] = features(t, raw, names)[1]
    z["item"] = names[:, 1]
    z["p"] = p
    z["mass"] = mass(p)
    z["shot"] = shot(t)
    with np.load(bay("strict")) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["price"] = (f["cost"] * p["count"]).sum(1)
        z["original"] = (f["cost"] * ref["count"]).sum(1)
    best = mass(ref)
    live = t["live"]
    visible = t["geom"][:, 3, :, :, 3] > 0
    enemy = np.arange(10) // 5
    clear = (visible & (enemy[:, None] != enemy)).any(2)
    dt = t["dt"]
    gun = z["labels"]["who"] < 5
    for key, cut, allow, bins in [
        ("late", 0.10, live, [5]),
        ("unseen", 0.10, live & ~clear, [5]),
        ("middle", 0.12, live, [3]),
        ("instant", 0.20, live, [0]),
    ]:
        col = bins[0]
        select = np.where(allow, z["mass"][:, :, col], -1)
        prior = np.where(allow, best[:, :, col], -1)
        prob = select.max(1)
        eligible = np.flatnonzero(prob >= cut)
        ix = eligible[v.first(z["r"][eligible], t["clock"][eligible], prob[eligible])]
        j = select[ix].argmax(1)
        label = {5: (dt >= 80) & (dt <= 128), 3: gun & (dt >= 49) & (dt <= 79), 0: gun & (dt <= 8)}[col] & live
        hit = label[ix, j]
        priorhit = label[ix, prior[ix].argmax(1)]
        same = z["loss"][ix, j] > 0
        trade = z["labels"]["returned"].reshape(len(dt), 10, 5).any(2)[ix, j]
        yield dict(
            z=z,
            key=key,
            cut=cut,
            rounds=len(np.unique(t["r"][allow.any(1)])),
            rows=ix,
            j=j,
            p=prob[ix],
            old=prior[ix, j],
            col=col,
            ok=hit,
            correct=priorhit,
            trade=trade,
            same=same,
            dt=dt[ix, j],
            shot=z["shot"][ix, j],
            won=(z["y"][ix] > 0) == (j < 5),
        )


def main():
    out = []
    for g in calls():
        ok = g["ok"]
        dt = g["dt"]
        out.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                rounds=g["rounds"],
                calls=len(ok),
                coverage=len(ok) / g["rounds"],
                hits=ok.sum(),
                miss=(~ok).sum(),
                pred=g["p"].mean(),
                rate=ok.mean(),
                old=g["correct"].sum(),
                fell=g["same"].sum(),
                traded=(ok & g["trade"]).sum(),
                lead=np.median(dt[ok]) / 64,
                second=(ok & (dt >= 64)).sum(),
                before_fire=(ok & (dt >= 64) & (g["shot"] >= 64)).sum(),
                won=(ok & g["won"]).sum(),
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "monazitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
