"""All live attackers against the approaching CT. No fire event is assigned an inferred target."""

import numpy as np
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclaserelaypair16 import axis, project
from crocoiteeuclaseweftdata16 import read, store


def main():
    o = read("tap", store)
    i, g = np.where(o["x"][:, 32, :5, 0] > 0)
    j = o["j"][i]
    tick = o["tick"][i]
    r = o["r"][i].astype(np.int64)
    rr, time, actor, v, gun, kind, dmg = events()

    def next_event(k, who, ally=False):
        valid = (kind == k) & (gun == 1) & (actor >= 0) & (actor < 10)
        if k == 0:
            valid &= dmg > 0
        if k != 2:
            valid &= (v >= 0) & (v < 10) & (actor // 5 != v // 5)
        target = np.where(who == g, j, g)
        if ally:
            valid &= actor >= 5
            target = g
        code = rr * 100 + (0 if ally else actor * 10) + (0 if k == 2 else v)
        want = r * 100 + (0 if ally else who * 10) + (0 if k == 2 else target)
        keys = np.sort(code[valid] * 10**7 + time[valid])
        base = want * 10**7 + tick
        return np.minimum(9999, np.r_[keys, 10**17][np.searchsorted(keys, base, "right")] - base)

    hit = next_event(0, g)
    kill = next_event(1, g)
    fire = next_event(2, g)
    counter = next_event(0, j)
    # Match specifically to another CT, even if the approaching CT dealt damage first.
    help_delay = np.full(len(i), 9999)
    for slot in range(5, 10):
        when = next_event(0, np.full(len(i), slot))
        help_delay = np.minimum(help_delay, np.where(j != slot, when, 9999))
    valid = o["valid"][i]
    x = o["x"][i, :, g].astype(float)
    live = (x[:, :, 0] > 0) & valid
    defender = (o["x"][i, :, j, 0] > 0) & valid
    gaze = axis(x)
    delta = o["bomb"][i] - x[:, 32, 2:5]
    delta[:, 2] += 45 - 64 + 18 * x[:, 32, 7]
    unit = delta / np.linalg.norm(delta, axis=1).clip(1)[:, None]
    error = project(gaze, unit[:, None])
    left = unit[:, [1, 0, 2]] * np.array([-1, 1, 1])
    right = unit[:, [1, 0, 2]] * np.array([1, -1, 1])
    wrong = project(gaze, np.where((i % 2 == 0)[:, None, None], left[:, None], right[:, None]))
    dead = (~defender[:, 33:]) & valid[:, 33:]
    death = np.where(dead.any(1), 1 + dead.argmax(1), 9999)
    assert (kill[kill <= 128] == death[kill <= 128]).all()
    out = dict(
        i=i,
        g=g,
        j=j,
        r=r,
        live=live,
        defender=defender,
        error=error,
        wrong=wrong,
        hit=hit,
        kill=kill,
        fire=fire,
        counter=counter,
        help=help_delay,
        death=death,
    )
    for actual in (True, False):
        m = o["actual"][i] == actual
        print(
            actual,
            m.sum(),
            (m & (hit <= 64)).sum(),
            (m & (kill <= 128)).sum(),
            (m & (fire <= 64)).sum(),
            (m & (help_delay <= 64)).sum(),
        )
    np.savez(store("answer"), **out)


if __name__ == "__main__":
    main()
