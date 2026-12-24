"""Build survivor-to-killer opportunities and subsequent directed damage, kill and repeat labels."""

import numpy as np
from crocoiteeuclaseflintpose16 import read
from crocoiteeuclaseloomlabel16 import data, events, store
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaserelaypair16 import axis, project


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1)


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    x = z["x"].astype(float)
    live = x[:, -1, :, 0] > 0
    u, g = np.where(live & (np.arange(10) // 5 == z["h"][:, None] // 5))
    j, h, i, dt = [z[k][u] for k in ["j", "h", "i", "dt"]]
    assert (g != h).all()
    r = n["r"][i]
    tick = n["tick"][i] + dt
    rr, t, actor, v, gun, kind, dmg = events()

    def after(shooter, target, k):
        valid = (gun == 1) & (kind == k) & (actor >= 0) & (v >= 0) & (actor // 5 != v // 5)
        if k == 0:
            valid &= dmg > 0
        base = (r.astype(np.int64) * 100 + shooter * 10 + target) * 10**7 + tick
        keys = np.sort((rr[valid] * 100 + actor[valid] * 10 + v[valid]) * 10**7 + t[valid])
        return np.minimum(9999, np.r_[keys, 10**17][np.searchsorted(keys, base, "right")] - base)

    hurt = after(g, j, 0)
    trade = after(g, j, 1)
    loss = after(j, g, 1)
    taken = after(j, g, 0)

    def soonest(t):
        y = np.full(len(x), 9999)
        np.minimum.at(y, u, t)
        return y

    repeat = soonest(loss)
    kill = soonest(trade)
    damage = soonest(hurt)
    assert ((trade > 128) | (hurt <= trade)).all()
    wrong = rotate(live)[u, g]
    origin = x[u, -2, h, 2:5]
    ally = x[u, -2, g, 2:5]
    enemy = x[u, -2, j, 2:5]
    dist = np.linalg.norm(ally - enemy, axis=1)
    spacing = np.linalg.norm(ally - origin, axis=1)
    width = project(unit(ally - enemy), unit(origin - enemy))

    def sight(lag):
        return z["wall" + lag][u, g, j] & ~z["smoke" + lag][u, g, j]

    def look(who):
        gaze = axis(x[u, :, who])
        target = enemy - x[u, -2, who, 2:5]
        target[:, 2] += -19 - 14 * x[u, -2, j, 7] + 18 * x[u, -2, who, 7]
        err = project(gaze, unit(target)[:, None])
        np.testing.assert_allclose(err[:, -2], z["angle1"][u, who, j], atol=0.02)
        return np.c_[err[:, -2], err[:, 0], err[:, 1], project(gaze[:, 0], gaze[:, -2])]

    c = z["cues"]

    def signals(who):
        return np.c_[c[u, :9, who].any(1), c[u, 9:, who].any(1)]

    aim = look(g)
    fake = look(wrong)
    print(
        len(u),
        len(x),
        len(np.unique(r)),
        (damage <= 64).sum(),
        (kill <= 128).sum(),
        (repeat <= 128).sum(),
        ((kill <= 128) & (kill < repeat)).sum(),
        (g != wrong).sum(),
    )
    np.savez(
        store("pair"),
        u=u,
        g=g,
        j=j,
        h=h,
        i=i,
        r=r,
        tick=tick,
        trade=trade,
        hurt=hurt,
        taken=taken,
        loss=loss,
        kill=kill,
        damage=damage,
        repeat=repeat,
        wrong=wrong,
        dist=dist,
        spacing=spacing,
        width=width,
        aim=aim,
        fake=fake,
        clear=sight("1"),
        before=sight("16"),
        own=signals(g),
        foe=signals(j),
        other=signals(wrong),
    )


if __name__ == "__main__":
    main()
