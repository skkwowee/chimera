"""As-of health, crossfire, cue and timing controls in order of victim then shooter."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasequiverland16 import north, store


def inputs(a, r, n):
    v, g = a["v"], a["g"]
    k = np.arange(len(v))
    j = np.arange(10)
    x = a["pose"].astype(float)
    pos = x[:, -1, :, 2:5]
    hp = x[:, -1, :, 0] / 100
    live = hp > 0
    gear = n["state"][a["i"], :, 1] * live
    team = j // 5 == v[:, None] // 5
    age = a["now"] / 1280
    dist = np.linalg.norm(pos - a["bomb"][:, None], axis=2)
    close = np.exp(-dist / 800) * live
    side = (v < 5) * 1.0

    def total(z):
        return np.c_[(team * z).sum(1), ((~team) * z).sum(1)]

    def pair(z):
        return np.c_[z[k, v], z[k, g]]

    def delta(z):
        return z[:, 0] - z[:, 1]

    perm = rotate(live)
    assert live[k, v].all() and live[k, g].all()
    count = total(live)
    health = total(hp)
    equipment = total(gear)
    gap = np.linalg.norm(pos[k, v] - pos[k, g], axis=1)
    tempo = np.c_[age, side, age * side]
    own = np.c_[count, health, equipment]
    base = np.c_[own, tempo]
    pairhp = pair(hp)
    deltaHP = a["delta"] / 100
    roster = np.c_[base, pairhp, pair(gear), deltaHP]
    travel = np.c_[np.exp(-gap / 800), pair(close), total(close), np.abs(pos[k, v, 2] - pos[k, g, 2]) / 128]
    prev = x[:, -2, :, 2:5]
    speed = np.linalg.norm(pos - prev, axis=2).clip(max=40) / 32
    speed *= a["now"][:, None] >= 8
    motion = np.c_[pair(speed), pair(x[:, -1, :, 7]), pair(np.abs(pos[:, :, 2] - prev[:, :, 2]).clip(max=32) / 32)]

    def eyes(lag):
        d = str(lag)
        ray = r["wall" + d]
        clear = ray & ~r["smoke" + d]
        focus = np.exp(-r["angle" + d] / 9)
        flash = 1 - (r["flash" + d] / 2).clip(0, 1)
        return ray, clear, focus, flash

    def pairview(lag, swap=False):
        wall, clear, focus, flash = eyes(lag)

        def one(i, h):
            source = perm[k, i] if swap else i
            f = focus[k, source, h]
            sight = clear[k, i, h]
            return np.c_[wall[k, i, h], sight, f, flash[k, source], sight * f * flash[k, source]]

        return np.c_[one(v, g), one(g, v)]

    def helper(lag, swap=False):
        wall, clear, focus, flash = eyes(lag)

        def one(i, h):
            allowed = live & (j // 5 == i[:, None] // 5) & (j != i[:, None])
            other = np.broadcast_to(j, live.shape).copy()
            if swap:
                for shift in range(4, 0, -1):
                    alt = j // 5 * 5 + (j + shift) % 5
                    other = np.where(allowed[:, alt], alt, other)
            mate = k[:, None]
            sight = clear[mate, j, h[:, None]]
            aim = focus[mate, other, h[:, None]]
            lock = sight * aim * flash[mate, other]
            range1 = np.exp(-np.linalg.norm(pos - pos[k, h, None], axis=2) / 900)
            range2 = np.exp(-np.linalg.norm(pos - pos[k, i, None], axis=2) / 900)

            def best(z):
                return (z * allowed).max(1)

            return np.c_[best(range1), best(range2), best(sight), best(aim), best(lock), best(lock * range2)]

        return np.c_[one(v, g), one(g, v)]

    def events(swap=False):
        q = a["cues"].transpose(0, 2, 1, 3).reshape(len(k), 10, 4).clip(0, 2)
        q = q[k[:, None], perm] if swap else q
        return np.c_[q[k, v], q[k, g]]

    vision = pairview(0)
    cover = helper(0)
    old = pairview(16)
    events0 = events()
    teamcue = np.hstack(
        [total(z * live) for z in a["cues"].reshape(len(k), 2, 10, 2).transpose(1, 3, 0, 2).reshape(4, len(k), 10)]
    )
    return dict(
        base=base,
        roster=roster,
        travel=travel,
        motion=motion,
        vision=vision,
        lag=old,
        swap=pairview(0, True),
        cover=cover,
        other=helper(0, True),
        prior=helper(16),
        action=events0,
        fake=events(True),
        team=teamcue,
        turn=vision[:, [2, 7]] - old[:, [2, 7]],
        lean=np.c_[delta(count), delta(health), delta(equipment), side, age, age * side, delta(pairhp), deltaHP],
    )


def main():
    with np.load(store("land")) as a, np.load(store("ray")) as r, np.load(north("nav")) as n:
        fields = inputs(dict(a), dict(r), dict(n))
        assert all(np.isfinite(x).all() for x in fields.values())
        np.savez(store("field"), **fields)


if __name__ == "__main__":
    main()
