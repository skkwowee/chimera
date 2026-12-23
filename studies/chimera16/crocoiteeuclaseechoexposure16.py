"""First subsequent gun kill per opening. Which surviving rival
can see the killer at the next grid sample? Outcomes only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseechotrade16 import GRID, OUT, RAW, RAY, development, events, sample
from crocoiteeuclasepeelcontrast16 import contrasts


def extract(z, b, a, r, e):
    y = b["y"]
    f = events(z, b, y)
    q, j, u = b["q"], b["j"], b["u"]
    kill = b["kill"]
    hit = kill <= 64
    i = b["s"][q]
    rnd = z["r"][i]
    offset = 32 * (1 + j) + kill.clip(max=64)
    # Prefer longest prediction lead for repeated observations of a kill.
    order = np.lexsort((u, j, offset, q))
    order = order[hit[order]]
    ix = order[np.unique(q[order], return_index=True)[1]]
    first = np.zeros(len(q), bool)
    first[ix] = True
    h = 4 * j + (kill.clip(max=64) + 7) // 8
    body = a["x"][q, h]
    alive = body[:, :, 5] > 0
    rivals = (np.arange(10) // 5 != u[:, None] // 5) & alive
    now = r["seen"][q, h, :, u]
    before = r["seen"][q, h - 1, :, u] & rivals
    np.testing.assert_array_equal(now, f["seen"])
    assert not (now & ~rivals).any()
    rid, t, src, dst, gun, kind, _ = e["events"].T
    k = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 1) & (gun == 1)
    stream = (100 * rid[k].astype(np.int64) + dst[k]) * 10**7 + t[k]
    rank = np.argsort(stream)
    after = (100 * rnd.astype(np.int64) + u) * 10**7 + z["t"][i] + offset
    idx = np.searchsorted(stream[rank], after, "right")
    who = np.r_[src[k][rank], 0][idx]
    trade = f["reply"] <= 128
    trade &= hit
    np.testing.assert_array_equal(trade, y[:, 6] > 0)
    assert np.all(rivals[np.where(trade & f["alive"])[0], who[trade & f["alive"]]])
    return q, u, rnd, h, alive, rivals, now, before, body, trade, who, first, f


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(RAW) as a, np.load(RAY) as r, np.load(OUT / "popfire-local.npz") as e:
        q, u, rnd, h, alive, rivals, now, before, body, trade, who, first, f = extract(z, b, a, r, e)
        # Expected same-observer success if the responder were uniform among surviving rivals.
        same = now[np.arange(len(u)), who] & trade
        chance = trade * now.sum(1) / rivals.sum(1).clip(1)
        win = (d.win.to_numpy()[rnd] > 0) == (u < 5)
        series = d.series.to_numpy()[rnd]
        outcomes = np.c_[trade, trade & (f["reply"] <= 32), trade & (f["reply"] > 32), same, chance, same - chance, win]
        names = ["reply", "fast", "slow", "same", "uniform", "excess", "win"]
        ok = first & f["alive"] & rivals.any(1)
        print(
            "first,down,no rival", first.sum(), (first & ~f["alive"]).sum(), (first & f["alive"] & ~rivals.any(1)).sum()
        )
        previous = before.any(1)
        exposure = now.any(1)
        hp = body[np.arange(len(u)), u, 5]
        strata = (
            (hp <= 50).astype(int)
            + 2 * (rivals.sum(1) >= 4)
            + 4 * (alive.sum(1) - rivals.sum(1) > rivals.sum(1))
            + 8 * (u < 5)
        )
        for name, mask, group, code in [
            ("raw", ok, exposure, q * 0),
            ("matched", ok, exposure, strata + 16 * previous),
            ("new", ok & ~previous, exposure, q * 0),
            ("held", ok & previous, exposure, q * 0),
            ("prior", ok, previous, q * 0),
        ]:
            contrasts(rows, series, name, mask, group, code, outcomes, names)
        for flag in (False, True):
            print(flag, outcomes[ok & (exposure == flag)].sum(0))
    pd.DataFrame(rows).rename(columns={"covered": "exposed", "control": "other"}).to_csv(
        OUT / "crocoiteeuclaseechoexposure.csv", index=False, float_format="%.10f"
    )


if __name__ == "__main__":
    main()
