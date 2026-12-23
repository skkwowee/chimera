"""Allocate the next second's enemy gun damage to directed rival slots.
All quantities here are training targets and post-game diagnostics."""

import numpy as np
from crocoiteeuclasebalancescore16 import FILE as DATA
from crocoiteeuclasebalancescore16 import OUT
from crocoiteeuclasestridenet16 import GRID, ROOT, sample

FILE = ROOT / "crocoiteeuclasestridelabel-local.npz"


def targets(z, b, a):
    t, u, v, live = b["t"], b["u"], b["v"], b["live"]
    i = b["s"][b["q"]]
    clock = z["t"][i] + 32 * (b["j"] + 1)
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, tick, src, dst, gun, kind, dmg = f["events"].T
    valid = (gun == 1) & (kind == 0) & (dmg > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    k = (100 * rnd[valid].astype(np.int64) + 10 * src[valid] + dst[valid]) * 10**7 + tick[valid]
    order = np.argsort(k, kind="stable")
    prefix = np.r_[0, np.cumsum(dmg[valid][order])]
    ref = (100 * z["r"][i, None].astype(np.int64) + 10 * v + u[:, None]) * 10**7 + clock[:, None]

    def total(offset):
        return prefix[np.searchsorted(k[order], ref + offset, "right")]

    before = total(0)
    early = total(32) - before
    raw = total(64) - before
    hp = np.rint(100 * a["hp"][t, u])
    loss = np.rint(100 * a["actual"][t, u])
    assert (hp > 0).all() and not raw[~live].any()
    # dmg_health can exceed remaining HP on lethal events. Attribute
    # the excess to the lethal source before capping other discrepancies.
    kill = b["pair"][:, :, 7]
    excess = (raw.sum(1) - loss).clip(0)
    applied = (raw - excess[:, None] * kill).clip(0)
    cap = np.minimum(1, loss / applied.sum(1).clip(1))
    damage = applied * cap[:, None] / hp[:, None]
    assert np.all(damage.sum(1) <= b["y"][:, 2] + 1e-6)
    pair = b["pair"]
    y = np.stack(
        [damage, kill, pair[:, :, 6], pair[:, :, 0], pair[:, :, 3], pair[:, :, 8], pair[:, :, 9], early > 0], 2
    )
    assert not y[~live].any()
    return y.astype("f"), raw.sum(1), loss


def main():
    z = sample()
    with np.load(GRID) as b, np.load(DATA) as a:
        y, raw, loss = targets(z, b, a)
        print(len(y), y.sum((0, 1)), (raw > loss).sum(), (raw < loss).sum(), raw.sum(), loss.sum())
        np.savez(FILE, y=y, raw=raw, loss=loss)


if __name__ == "__main__":
    main()
