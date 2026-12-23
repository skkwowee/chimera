"""Outcomes after pickup. Inputs are sliced at their own forecast clocks."""

import numpy as np
from crocoiteeuclasekitecast16 import FILE as CAST
from crocoiteeuclasekiteraw16 import FILE as RAW
from crocoiteeuclasekiteraw16 import OUT, development
from crocoitefeednet16 import g

FILE = OUT / "crocoiteeuclasekitedata-local.npz"


def delay(z):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    ok = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    key = r.astype(np.int64) * 100
    i = np.arange(10)
    now = (100 * z["r"][:, None, None].astype(np.int64) + 10 * i[None, :, None] + i[None, None, :]) * 10**7 + z["t"][
        :, None, None
    ]

    def first(mask):
        a = np.sort((key[mask] + 10 * src[mask] + dst[mask]) * 10**7 + t[mask])
        lag = np.r_[a, 10**18][np.searchsorted(a, now, "right")] - now
        return lag.clip(1, 193)

    dead = first(ok & (kind == 1))
    hit = first(ok & (((kind == 0) & (hp > 0)) | (kind == 1)))
    return dead, hit


def targets(z):
    n = len(z["r"])
    idx = np.arange(n)
    w = z["w"]
    dead, hit = delay(z)
    enemy = dead[idx, 5:, w]
    damage = hit[idx, 5:, w]
    kill = enemy.min(1)
    gun = enemy.argmin(1) + 5
    takedown = dead[idx, :5, gun].min(1)
    # Response by any teammate within one second, allowing intervening events.
    reply = (kill <= 128) & (takedown > kill) & (takedown <= kill + 64)
    contested = damage.min(1) <= 128
    death = kill <= 128
    other = np.arange(5) != w[:, None]
    ally = np.where(other[:, :, None], hit[:, :5, 5:], 193).min(1)
    selfhit = hit[idx, w, 5:]
    support = (ally < damage) & (ally <= 128)
    first = damage.argmin(1)
    lead = (damage == damage.min(1, keepdims=True)).sum(1)
    assert np.all(~death | contested)
    return dict(
        kill=kill,
        damage=damage,
        gun=gun,
        reply=reply,
        death=death,
        hurt=contested,
        ally=ally,
        support=support,
        selfhit=selfhit,
        first=first,
        tie=contested & (lead > 1),
    )


def main():
    d = development()[0]
    with np.load(RAW) as f:
        z = dict(f)
    y = targets(z)
    n = len(z["r"])
    live = z["x"][:, 3, :, 5] > 0
    print(n, len(np.unique(z["r"])), (z["t"] == z["drop"]).sum())
    print({k: int(v.sum()) for k, v in y.items() if v.dtype == bool})
    print("invalid", ((y["damage"] <= 128) & ~live[:, 5:]).sum())
    assert not ((y["damage"] <= 128) & ~live[:, 5:]).any()
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        assert not (tr & te).any() and (te.sum(0) == 1).all()
        y.update({split + "_tr": tr, split + "_te": te})
    y["win"] = d.win.to_numpy()[z["r"]].astype(float)
    np.savez(FILE, **y)


def load():
    with np.load(RAW) as a, np.load(FILE) as f, np.load(CAST) as c:
        return dict(a), dict(f), c["sight"], development()[0]


if __name__ == "__main__":
    main()
