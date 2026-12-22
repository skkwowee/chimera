"""Peony. Independently replay every development joint class."""

import numpy as np
from peonynet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    active = np.flatnonzero(z["active"])
    lo, hi = np.searchsorted(ev[:, 0], [z["r"][active], z["r"][active] + 1])
    n = quiet = trades = old = short = expired = returned = dead = tag = 0
    ties = [0, 0]
    for b, l, r in zip(active, lo, hi, strict=True):
        at = z["tick"][b]
        events = ev[l:r]
        dt = events[:, 1] - at
        events = events[(dt > -32) & (dt <= 320)]
        _, tick, x, k, gun, kind, hp = events.T
        later = tick > at
        assert (tick <= at + z["remaining"][b]).all()
        fire = (gun > 0) & (kind == 2)
        duel = (gun > 0) & (x >= 0) & (k >= 0) & (x // 5 != k // 5)
        hit = duel & (kind == 0) & (hp > 0)
        lethal = duel & (kind == 1)
        for actor in np.flatnonzero(z["live"][b]):
            n += 1
            p = ~later & (((fire | hit) & (x == actor)) | (hit & (k == actor)))
            assert p.any() == t["prior"][b, actor].any()
            use = not p.any() and actor // 5 != z["i"][b] // 5
            quiet += int(use)
            kills = later & lethal & (x == actor) & (tick <= at + 192)
            y = 230
            if kills.any():
                first = tick[kills].min()
                foes = set(k[kills & (tick == first)])
                target = min(foes)
                ties[0] += int(len(foes) > 1)
                assert first == at + t["lag"][b, actor] and target == t["mark"][b, actor]
                end = first + 128
                done = at + z["remaining"][b] < end
                fall = later & (kind == 1) & (k == actor) & (tick <= end)
                if fall.any():
                    assert tick[fall].min() == at + t["death"][b, actor]
                after = hit & (tick > first) & (tick <= end) & (k == actor) & (x != target)
                if after.any():
                    moment = tick[after].min()
                    guns = set(x[after & (tick == moment)])
                    slot = min(guns)
                    ties[1] += int(len(guns) > 1)
                    status = (slot % 5) * 4 + 2 * int(moment > first + 64) + int(fall.any())
                    assert t["answer"][b, actor] == slot and t["delay"][b, actor] == moment - first
                else:
                    status = 22 if fall.any() else 20 + int(done)
                y = 46 * (target % 5) + 23 * int(first >= at + 64) + status
                if use and target == z["i"][b]:
                    trades += 1
                    returned += int(after.any())
                    dead += int(fall.any())
                    short += int(done and not fall.any())
                    tag += int(after.any() and fall.any())
                    prev = t["dead"][b, actor] > 192
                    old += int(prev)
                    expired += int(prev and fall.any())
            assert y == t["code"][b, actor], (y, b, actor, t["code"][b, actor])
    print("checked, quiet, tied", n, quiet, ties)
    print(
        "trades, hit, dead, hit-dead, shortened alive, old alive, died later",
        trades,
        returned,
        dead,
        tag,
        short,
        old,
        expired,
    )


if __name__ == "__main__":
    main()
