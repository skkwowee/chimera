"""Pre-read support for each hypothetical first postplant victim and killer."""

import numpy as np
from crocoiteeuclasepivotfield16 import C, T, actions, lumen, north, raw, store


def help_fields(n, s):
    live = n["live"]
    a, b = np.r_[T, C], np.r_[C, T]
    mask = live[:, a] & live[:, b]
    i, j = np.where(mask)
    killer = a[j]
    victim = b[j]
    side = victim // 5
    mate = side[:, None] * 5 + np.arange(5)
    h = i[:, None]
    valid = live[h, mate] & (mate != victim[:, None])
    allowed = valid.any(1)
    xyz = s["xyz"]

    def dist(u, v):
        return np.linalg.norm(xyz[h, u] - xyz[h, v], axis=2).clip(1)

    own = dist(mate, victim[:, None])
    enemy = dist(mate, killer[:, None])
    gap = dist(killer[:, None], victim[:, None])[:, 0]
    near = np.exp(-own / 800)
    reach = np.exp(-enemy / 800)
    angle = ((own**2 + gap[:, None] ** 2 - enemy**2) / (2 * own * gap[:, None])).clip(-1, 1)
    ready = (s["x"][:, :, 8] > 0) & (s["x"][:, :, 9] == 0)
    clear = (1 - (s["remain"] / 2).clip(0, 1)) * ready
    age = np.exp(-s["age"][i, None] / 128)
    act = actions(n)

    def best(v):
        return (v * valid).max(1)

    def rep(v):
        return np.repeat(v[:, None, :], 2, 1)

    def hand(slot):
        dv = xyz[h, killer[:, None]] - xyz[h, mate]
        focus = np.exp(-5 * np.arccos(((s["axis"][h, slot] * dv).sum(2) / enemy).clip(-1, 1)))
        view = s["view"][h, mate, killer[:, None]]
        lock = focus * clear[h, slot] * age
        return rep(
            np.c_[
                best(lock),
                best(lock * view),
                best(near * lock),
                best(view * age),
                best(near * act[h, slot, 5]),
                best(near * act[h, slot, 4]),
                best(near * act[h, slot, 2]),
                best(near * act[h, slot, 1]),
            ]
        )

    def route():
        # Who among the victim's teammates sees the killer's next waypoint?
        ray = n["ray"][i, killer]
        cone = n["cone"][i, killer]
        ok = np.zeros((len(i), 10), bool)
        ok[h, mate] = valid
        backup = ray * ok[:, None, None, :]
        sight = (backup * cone * clear[i, None, None, :]).max(3)
        same = ray[np.arange(len(i)), :, :, victim]
        nav = np.exp(-n["dist"][:, 1, :, :, 0] / 1100)
        arrival = (nav[h, mate] * valid[:, :, None]).max(1)
        return np.stack(
            [
                arrival,
                nav[i, victim],
                nav[i, killer],
                backup.any(3).mean(2),
                (backup.any(3) * same).mean(2),
                sight.mean(2) * age,
            ],
            2,
        )

    # Rotate heading, readiness and activity only among the possible helpers.
    choice = mate.copy()
    for step in range(4, 0, -1):
        cur = (mate + step) % 5 + 5 * side[:, None]
        choice = np.where(live[h, cur] & (cur != victim[:, None]), cur, choice)
    base = rep(np.c_[side, valid.sum(1), live[i].sum(1), n["state"][i, killer, :2], n["state"][i, victim, :2]])
    ranges = rep(
        np.c_[
            np.exp(-gap / 800),
            best(near),
            best(reach),
            best(near * reach),
            best(near * (1 + angle)),
            best(near * (1 - angle)),
        ]
    )
    return dict(i=i, j=j, allowed=allowed, base=base, ranges=ranges, route=route(), hand=hand(mate), wrong=hand(choice))


def main():
    with np.load(north("nav")) as a, np.load(lumen("snap")) as b:
        data = help_fields(dict(a), raw(b, "all", 0))
        print(len(data["i"]), data["allowed"].sum())
        assert all(np.isfinite(x).all() for x in data.values())
        np.savez(store("help"), **data)


if __name__ == "__main__":
    main()
