"""Which survivors fire in the final eight ticks before the +16 forecast? Development only."""

from functools import partial

import numpy as np
from worldkillcue16 import cues, main, select, trigger


def burst(features, context, shooter, u, i, j, swap, encode, early, late):
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "reaction", "ready", "early", "late", "fire")}
    actors = np.c_[i, j]
    killer = actors == shooter[u, None]
    foe = actors // 5 != shooter[u, None] // 5
    support = ~(killer | foe)
    shot = late[:, :2]
    start = early[:, :2]
    alt = encode(swap[u, i], swap[u, j], 1)[:, :2]
    np.testing.assert_array_equal(shot[killer], alt[killer])
    for name, role in [("killer", killer), ("foe", foe), ("support", support)]:
        print(
            name,
            "early,late,late with no early shot by that player",
            *[len(np.unique(u[(role & m).any(1)])) for m in (start > 0, shot > 0, (shot > 0) & (start == 0))],
            flush=True,
        )

    def add(*parts):
        return np.column_stack([bank["ready"], *parts])

    bank.update(
        burst=add(shot),
        prior=add(start),
        wrong=add(alt),
        killer=add(shot * killer),
        others=add(shot * ~killer),
        foe=add(shot * foe),
        support=add(shot * support),
        direction=add(shot[:, :1]),
        victim=add(shot[:, 1:]),
        onset=add(shot * (start == 0)),
        continued=add(shot * (start > 0)),
        split=add(shot * (start == 0), shot * (start > 0)),
    )
    tests = [
        ("burst", k)
        for k in (
            "ready",
            "reaction",
            "prior",
            "fire",
            "late",
            "wrong",
            "killer",
            "others",
            "foe",
            "support",
            "direction",
            "victim",
            "onset",
            "continued",
            "split",
        )
    ] + [("late", "ready"), ("others", "wrong")]
    values = [("burst", "direct"), ("late", "direct"), ("burst", "reaction")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(trigger, landmark=partial(select, extension=partial(cues, extension=burst)), output="worldkillburst16"),
        edges=True,
    )
