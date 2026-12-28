"""All live opposing sight lines and facing controls. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from recoverfield16 import rays
from worldfirstcal16 import OUT, evaluate, main, report
from worldsiteaccess16 import distances, features


def design(frame, now, age):
    live = now[:, :, 5] > 0
    team = np.arange(10) // 5
    pairs = live[:, :, None] & live[:, None, :] & (team[:, None] != team[None, :])
    wall, smoke = rays(frame, now, age / 64)
    wall &= pairs
    clear = wall & ~smoke
    ready = clear & (now[:, :, 14, None] < 0.1)
    peer = rotate(live)
    row = np.arange(len(now))[:, None]
    other = now.copy()
    other[:, :, 3:5] = now[row, peer, 3:5]
    assert live[row, peer][live].all()
    for side in (slice(0, 5), slice(5, 10)):
        np.testing.assert_allclose(
            np.sort((other[:, :, 3:5] * live[:, :, None])[:, side], axis=1),
            np.sort((now[:, :, 3:5] * live[:, :, None])[:, side], axis=1),
        )
    aim = np.exp(-degrees(now) / 16)
    wrong = np.exp(-degrees(other) / 16)
    print(
        "directed rays, no smoke, ready, ready within 16 degrees",
        *[int(m.sum()) for m in (wall, clear, ready, ready & (aim >= np.exp(-1)))],
        flush=True,
    )

    def pool(x):
        x = x.astype(float)

        def stats(a):
            targets = a.max(1)
            return np.c_[targets.max(1), targets.sum(1), a.max(2).sum(1), np.sort(a, axis=1)[:, -2].max(1)]

        return stats(x[:, :5]) - stats(x[:, 5:])

    def context(a):
        focus = ready * a
        unreturned = focus * (1 - focus.transpose(0, 2, 1))
        weak = focus * (1 - now[:, None, :, 5] / 100)
        return np.c_[pool(focus), pool(unreturned), pool(weak)]

    return dict(
        geometry=pool(wall),
        ready=pool(ready),
        aim=pool(aim * ready),
        raw=pool(aim * wall),
        clear=pool(aim * clear),
        swap=pool(wrong * ready),
        blocked=pool(aim * (pairs & ~wall)),
        blind_peer=pool(wrong * (pairs & ~wall)),
        combined=np.c_[context(aim), pool(aim * (pairs & ~wall))],
        combined_peer=np.c_[context(aim), pool(wrong * (pairs & ~wall))],
        context=context(aim),
        peer=context(wrong),
    )


def compare(
    rows, first, route, inputs, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number
):
    sign = 2 * state[:, 1] - 1
    base = np.c_[state, np.log(number[0]), np.log(number[1])]
    pressure = np.c_[base, first, first * sign, np.column_stack(features(route)) * sign[:, None]]
    bank = dict(
        base=base, pressure=pressure, **{name: np.c_[pressure, sign[:, None] * x] for name, x in inputs.items()}
    )
    refs = dict(
        blind_peer="blocked",
        combined="context",
        combined_peer="combined",
        geometry="pressure",
        ready="pressure",
        aim="pressure",
        raw="aim",
        clear="aim",
        swap="aim",
        blocked="aim",
        context="aim",
        peer="context",
    )
    report(rows, first, state[:, 1], split, fold, series, p, flags, target, mix, win, bank, refs)


def run(frame, k, stop, g, a, truth, models, now, age):
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    rows = []
    route = distances(frame, now)[0]
    inputs = design(frame, now, age)
    evaluate(frame, k, stop, g, a, truth, models, now, age, audit=partial(compare, rows, first, route, inputs))
    pd.DataFrame(rows).to_csv(OUT / "worldwatch16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True)
