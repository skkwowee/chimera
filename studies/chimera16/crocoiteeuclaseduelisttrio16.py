"""Isolated projected 2v1 components. Sequence outcomes use exact gun ticks.
The side with two players is the reference throughout."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclaseduelistscore16 import FILE, GRID, OUT, sample
from crocoiteeuclaseonsetgun16 import KIT, state


def triples(a, b):
    linked = a["project"] & (SIDE[:, None] != SIDE[None, :])
    ix, solo = np.where((a["size"] == 3) & (linked.sum(2) == 2))
    allies = np.where(linked[ix, solo])[1].reshape(-1, 2)
    assert len(ix) * 3 == (a["size"] == 3).sum()
    r = ix[:, None]
    lookup = np.full_like(a["hp"], -1, dtype=int)
    lookup[b["t"], b["u"]] = np.arange(len(b["u"]))
    pair = lookup[r, allies]
    lone = lookup[ix, solo]
    assert (pair >= 0).all() and (lone >= 0).all()
    return ix, solo, allies, lone, pair


def sequences(a, b, z, kit):
    ix, solo, allies, lone, pair = triples(a, b)
    r = ix[:, None]
    q, j = a["q"][ix], a["j"][ix]
    i = a["s"][q]
    time = 100 * z["r"][i].astype(np.int64) * 10**7 + z["t"][i] + 32 * (j + 1)
    np.testing.assert_array_equal(time % 10**7, kit["tick"][ix])
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, t, src, dst, gun, kind, dmg = f["events"].T
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def lag(shooter, target, event):
        k = legal & event
        seq = np.sort((rnd[k].astype(np.int64) * 100 + 10 * src[k] + dst[k]) * 10**7 + t[k])
        ref = time[:, None] + (10 * shooter + target) * 10**7
        return (np.r_[seq, 10**18][np.searchsorted(seq, ref, "right")] - ref).clip(max=256)

    hit = ((kind == 0) & (dmg > 0)) | (kind == 1)
    give = lag(allies, solo[:, None], hit)
    take = lag(solo[:, None], allies, hit)
    finish = lag(allies, solo[:, None], kind == 1)
    fall = lag(solo[:, None], allies, kind == 1)
    np.testing.assert_array_equal(finish <= 64, b["pair"][pair, solo[:, None] % 5, 6])
    np.testing.assert_array_equal(fall <= 64, b["pair"][pair, solo[:, None] % 5, 7])
    trade = ((fall <= 64) & (finish[:, ::-1] > fall) & (finish[:, ::-1] <= fall + 128)).any(1)
    view = b["x"][pair, solo[:, None] % 5][:, :, [18, 24, 30, 36]] > 0
    _, _, loaded, wait, *_ = state(kit, 1)
    ready = view & loaded[r, allies, None] & (wait[r, allies, None] <= np.arange(4) * 16 + 8)
    both = ready.all(1).any(1)
    both_now = ready[:, :, 0].all(1)
    seen = view[:, :, 0].any(1)
    now = a["actual"]
    swing = now[ix, solo] - now[r, allies].sum(1)
    win = np.where(solo < 5, 1 - a["win"][ix], a["win"][ix])
    outcome = np.c_[
        give.min(1) <= 64,
        (give <= 64).all(1),
        (give.min(1) <= 64) & (give.min(1) < take.min(1)),
        finish.min(1) <= 64,
        fall.min(1) <= 64,
        trade,
        now[ix, solo],
        now[r, allies].sum(1),
        swing,
        win,
    ]
    return dict(
        ix=ix,
        lone=lone,
        pair=pair,
        solo=solo,
        allies=allies,
        q=q,
        j=j,
        both=both,
        both_now=both_now,
        seen=seen,
        trade=trade,
        fall=fall,
        finish=finish,
        outcome=outcome,
    )


def main():
    rows = []
    z = sample()
    with np.load(FILE) as a, np.load(GRID) as b, np.load(KIT) as kit:
        v = sequences(a, b, z, kit)
        q = v["q"]
        order = np.lexsort((v["solo"], v["j"], q))
        first = order[np.unique(q[order], return_index=True)[1]]
        for name, idx in dict(all=np.arange(len(q)), first=first).items():
            for scope, m in dict(
                all=q >= 0,
                both=v["both"],
                other=~v["both"],
                now=v["both_now"],
                delayed=v["both"] & ~v["both_now"],
                unseen=~v["seen"],
            ).items():
                k = idx[m[idx]]
                if not len(k):
                    continue
                y = v["outcome"][k]
                row = dict(
                    panel=name,
                    scope=scope,
                    n=len(k),
                    rounds=len(np.unique(q[k])),
                    trades=int(y[:, 5].sum()),
                    deaths=int(y[:, 4].sum()),
                )
                row.update(
                    zip(
                        (
                            "contact",
                            "double_hit",
                            "first_hit",
                            "kill",
                            "loss",
                            "trade",
                            "enemy_hp",
                            "own_hp",
                            "swing",
                            "win",
                        ),
                        y.mean(0),
                        strict=True,
                    )
                )
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelisttrio.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
