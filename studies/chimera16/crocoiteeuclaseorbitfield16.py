"""Two hypothetical retakes per preplant read. No realized site as an input."""

import numpy as np
from crocoiteeuclasenorthfield16 import rotate, top
from crocoiteeuclaseorbitgear16 import north, store


def blocks(n, g):
    live = n["live"]
    row = np.arange(len(live))[:, None]
    alt = rotate(live)
    hp, gear, armor = n["state"].transpose(2, 0, 1)

    def stack(*q):
        return np.stack(q, axis=-1)

    def repeat(v):
        return np.repeat(v[:, None, :], 2, axis=1)

    def teams(v):
        return v.reshape(len(v), 2, 5, -1).sum(2).reshape(len(v), -1)

    def side(v):
        return v.reshape(len(v), 2, 5, 2).sum(2).transpose(0, 2, 1)

    count = teams(live)
    roster = repeat(
        np.c_[
            count,
            np.log(count.clip(1)),
            count == 1,
            teams(hp),
            teams(gear),
            teams(armor),
            teams(hp * gear),
            teams(live & (gear > 0.7)),
        ]
    )
    kit = g["kit"]
    kits = repeat(np.c_[kit.sum(1), kit.any(1)])
    gren = g["gren"]
    inventory = stack(gren[:, :, 0], gren[:, :, 1], gren[:, :, 2], gren[:, :, 3:].sum(2))
    utility = repeat(teams(inventory))
    now, old = [live[:, :, None] * np.exp(-n["dist"][:, j, :, :, 0] / 1100) for j in (1, 0)]
    t, c = now[:, :5], now[:, 5:]
    a, b = top(t, 1)
    u, v = top(c, 1)
    race = stack(a, b, u, v, a - u, b - v, t.sum(1), c.sum(1))
    move = side(now - old)
    # Count separate live players with smoke-clear lines to the same waypoint.
    ready = (n["x"][:, 2, :, 8] > 0) & (n["x"][:, 2, :, 9] == 0)
    fresh = np.exp(-n["age"][:, None] / 128)
    awake = (1 - (n["remain"] / 2).clip(0, 1)) * ready * live * fresh

    def exposure(dir):
        ray = n["ray"] * live[:, None, None, None, :]
        fields = []
        for v in (ray * 1.0, ray * dir * awake[:, None, None, None, :]):
            first, second = top(v, 4)
            for e in (first, second):
                fields.append(side(now * e.mean(3)))
        return np.concatenate(fields, 2)

    cross = exposure(n["cone"])

    def assignments(j):
        k = kit[row, j[:, 5:] - 5]
        access = k[:, :, None] * c
        owner = stack(access.max(1), (access * hp[:, 5:, None]).sum(1), (access * (1 - c)).sum(1))
        res = side(now * inventory[row, j].sum(2)[:, :, None])
        return np.concatenate([owner, res], 2)

    def action(v):
        loc = now[:, :, :, None] * v[:, :, None, :]
        return np.concatenate([loc[:, :5].sum(1), loc[:, 5:].sum(1)], 2)

    def cat(*v):
        return np.concatenate(v, 2)

    basic = cat(roster, kits, utility)
    lane = cat(basic, race)
    role = cat(lane, assignments(np.broadcast_to(np.arange(10), live.shape)))
    hold = cat(role, move, cross)
    return dict(
        roster=roster,
        kits=cat(roster, kits),
        utility=cat(roster, utility),
        stock=basic,
        race=lane,
        role=role,
        wrong=cat(lane, assignments(alt)),
        motion=cat(role, move),
        hold=hold,
        other=hold[:, ::-1],
        cue=cat(hold, action(n["act"])),
        swap=cat(hold, action(n["act"][row, alt])),
        late=cat(hold, action(n["act"][:, :, 4:])),
    )


def main():
    with np.load(north("nav")) as a, np.load(store("gear")) as g:
        fields = blocks(dict(a), dict(g))
        assert all(np.isfinite(v).all() for v in fields.values())
        for k, v in fields.items():
            print(k, v.shape)
        np.savez(store("field"), **fields)


if __name__ == "__main__":
    main()
