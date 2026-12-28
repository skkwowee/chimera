"""Same-site alignment and progress by current closest live players. Development spectator only."""

from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldfirstcal16 import OUT, evaluate, main, report
from worldsiteaccess16 import distances, features


def design(route, start, mid, live):
    home = route[:, :5].max(1).argmax(1)
    defense = route[:, 5:].max(1).argmax(1)
    row = np.arange(len(route))

    def ranks(values, independent=False):
        columns = []
        for rank in range(2):
            for flip in (0, 1):
                for off in (0, 5):
                    j = (defense if independent and off else home) ^ flip
                    slot = off + np.argsort(-route[row, off : off + 5, j], axis=1)[:, rank]
                    columns.append(values[row, slot, j] * live[row, slot])
        return np.column_stack(columns)

    near, second, gap = features(route)
    np.testing.assert_allclose(ranks(route), np.c_[near, second])
    aligned = ranks(route)
    static = np.c_[aligned, gap]
    motion = route - start
    peer = rotate(live)
    shuffled = motion[row[:, None], peer]
    assert live[row[:, None], peer][live].all()
    np.testing.assert_allclose(
        (shuffled * live[:, :, None]).reshape(-1, 2, 5, 2).sum(2), motion.reshape(-1, 2, 5, 2).sum(2), atol=1e-10
    )
    return dict(
        second=aligned,
        separate=ranks(route, True),
        pressure=static,
        progress=np.c_[static, ranks(motion)],
        swap=np.c_[static, ranks(shuffled)],
        speed=np.c_[static, abs(ranks(motion))],
        recent=np.c_[static, ranks(route - mid)],
        prior=np.c_[static, ranks(mid - start)],
    )


def compare(
    rows, first, inputs, split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, hp, number
):
    sign = 2 * state[:, 1] - 1
    base = np.c_[state, np.log(number[0]), np.log(number[1])]
    side = np.c_[base, first, first * sign]
    bank = dict(base=base, **{name: np.c_[side, sign[:, None] * x] for name, x in inputs.items()})
    refs = dict(
        separate="second", progress="pressure", swap="progress", speed="progress", recent="pressure", prior="pressure"
    )
    report(rows, first, state[:, 1], split, fold, series, p, flags, target, mix, win, bank, refs)


def run(frame, k, stop, g, a, truth, models, now, age, start, mid):
    first = frame.trigger_tick.eq(frame.groupby(["series", "demo", "round"]).trigger_tick.transform("min")).to_numpy()
    inputs = design(*(distances(frame, x)[0] for x in (now, start, mid)), now[:, :, 5] > 0)
    rows = []
    evaluate(frame, k, stop, g, a, truth, models, now, age, audit=partial(compare, rows, first, inputs))
    pd.DataFrame(rows).to_csv(OUT / "worldprogress16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run, with_state=True, with_history=True)
