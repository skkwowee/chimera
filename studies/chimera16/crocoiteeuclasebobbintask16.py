"""All active players. Targets include advance, interception, a return and survival."""

import numpy as np
from crocoiteeuclasebobbindata16 import read, store
from crocoiteeuclaseloomlabel16 import events


def main():
    o = read("data", store)
    i, j = np.where(o["live"])
    u, v = o["u"][i], o["v"][i]
    r = o["r"][i]
    tick = o["tick"][i]
    later = o["later"][i, :, j].astype(float)
    pos = o["x"][i, -1, j, 2:5]
    bomb = o["bomb"][i]
    now = np.linalg.norm(pos - bomb, axis=1)
    future = np.linalg.norm(later[:, :, 2:5] - bomb[:, None], axis=2)
    live = later[:, :, 0] > 0
    gain = now[:, None] - future
    # Approach means 80 units of net closure or starting the defuse.
    advance = live & ((gain >= 80) | (later[:, :, 1] > 0))
    retreat = live & (gain <= -80)

    def when(y):
        return np.where(y.any(1), y.argmax(1) + 1, 9999)

    rr, t, a, b, gun, kind, hp = events()
    keys = rr * 10**7 + t
    order = np.argsort(keys)
    start = r.astype(np.int64) * 10**7 + tick
    left = np.searchsorted(keys[order], start - 64, "right")
    right = np.searchsorted(keys[order], start + 128, "right")
    report = np.zeros((len(i), 2, 6), bool)
    y = np.full((len(i), 6), 9999)
    for h, (l, m) in enumerate(zip(left, right, strict=True)):
        ids = order[l:m]
        dt = t[ids] - tick[h]
        actor = a[ids]
        victim = b[ids]
        opposing = (actor >= 0) & (actor < 10) & (victim >= 0) & (victim < 10) & (actor // 5 != victim // 5)
        hit = opposing & (kind[ids] == 0) & (hp[ids] > 0)
        kill = opposing & (kind[ids] == 1) & (gun[ids] == 1)
        given = actor == j[h]
        taken = victim == j[h]
        for col, mask in enumerate(
            [
                hit & given,
                hit & taken,
                kill & given,
                (kind[ids] == 1) & taken,
                hit & given & (victim == u[h]),
                kill & given & (victim == u[h]),
            ]
        ):
            after = dt[mask & (dt > 0)]
            if len(after):
                y[h, col] = after.min()
        for col, mask in enumerate(
            [
                hit & given,
                hit & taken,
                hit & given & (victim == u[h]),
                hit & taken & (actor == u[h]),
                (kind[ids] == 2) & given,
                (kind[ids] == 3) & given,
            ]
        ):
            report[h, 0, col] = np.any(mask & (dt <= -32))
            report[h, 1, col] = np.any(mask & (dt > -32) & (dt <= 0))
    sent, hurt, frag, death, duel, reply = y.T
    ally = j // 5 == v // 5
    assert not ((reply <= 128) & ~ally).any()
    print(
        "slots,allies,CT slots,advance64,hit,reply96,death128",
        len(i),
        ally.sum(),
        sum(j >= 5),
        sum(when(advance) <= 64),
        sum(sent <= 64),
        sum(reply <= 96),
        sum(death <= 128),
    )
    print("valid", o["valid"][:, 63].sum(), o["valid"][:, 127].sum())
    np.savez(
        store("task"),
        i=i,
        j=j,
        u=u,
        v=v,
        ally=ally,
        report=report,
        sent=sent,
        hurt=hurt,
        frag=frag,
        death=death,
        duel=duel,
        reply=reply,
        advance=when(advance),
        retreat=when(retreat),
        dist=now,
    )


if __name__ == "__main__":
    main()
