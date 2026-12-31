"""Can a live helper's sampled sight duration predict first damage? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldsightgap16 import OFF, OUT, assess, compare, evaluate, load_poses, main, rays, score, test


def history(d, group, left, right, x, fresh, tick, *, now, age):
    poses = load_poses(d, now, age)
    frames = []
    for j, offset in enumerate(OFF[:5]):
        vis, smoke = rays(d, poses[:, j], (age + offset) / 64)
        frames.append(vis & ~smoke)
    lines = np.stack(frames, axis=-1)
    live = now[:, :, 5] > 0
    valid = (poses[:, :, :, 5] > 0).all(1)
    slot = np.arange(10)
    alt = np.full_like(live, -1, dtype=int)
    for i, row in enumerate(live):
        for team in (0, 1):
            ids = slot[row & (slot // 5 == team)]
            alt[i, ids] = np.roll(ids, 1)

    def direction(a, b):
        helper = live[group] & (slot // 5 == a[:, None] // 5) & (slot != a[:, None])
        assert np.isin(helper.sum(1), [3, 4]).all()

        def near(player):
            dist = np.linalg.norm(now[group, :, :3] - now[group, player, None, :3], axis=2)
            return np.exp(-dist / 600) * helper

        da, db = near(a), near(b)
        proximity = np.c_[helper.sum(1), da.max(1), db.max(1), (da * db).max(1)]

        def cover(target):
            edge = lines[group, :, target, :]
            active = helper & edge[:, :, -1]
            complete = valid[group] & valid[group, target, None] & helper
            current = np.c_[active.sum(1), (active * da).max(1), (active * db).max(1), (helper & ~complete).any(1)]
            span = (np.cumprod(edge[:, :, ::-1], axis=-1)[:, :, 1:] @ np.array([1, 7, 8, 16])) * complete
            assert not (span[~active] > 0).any()
            length = np.c_[span.max(1), (span * da).max(1), (span * db).max(1)] / 32
            return current, length

        current, length = cover(b)
        wrong = alt[group, b]
        assert (wrong != b).all() and (wrong // 5 == b // 5).all()
        return proximity, current, length, cover(wrong)[1]

    def pool(pair):
        return np.c_[np.maximum(*pair), np.minimum(*pair)]

    near, cur, duration, wrong = map(pool, zip(direction(left, right), direction(right, left), strict=True))
    base = np.c_[near, cur]
    rows = []
    for label, mask in [
        ("none", cur[:, 0] == 0),
        ("under_16", (cur[:, 0] > 0) & (duration[:, 0] < 0.5)),
        ("at_least_16", duration[:, 0] >= 0.5),
    ]:
        sel = mask & fresh
        rows.append(
            dict(
                state=label,
                pairs=sel.sum(),
                hits=(sel & (tick < 99)).sum(),
                timely=(sel & (tick >= 32) & (tick < 99)).sum(),
            )
        )
    assert sum(row["pairs"] for row in rows) == fresh.sum()
    print(rows)
    pd.DataFrame(rows).to_csv(OUT / "worldcoverage16_states.csv", index=False)
    return dict(near=near, current=base, duration=np.c_[base, duration], wrong=np.c_[base, wrong])


def bridge(*args, first, experiment):
    fn = partial(score, experiment=experiment, reference="current", output="worldcoverage16_scores.csv")
    return test(*args, first=first, extension=partial(assess, first=first, extension=fn))


def run(d, now, age, *args):
    fn = partial(bridge, experiment=partial(history, now=now, age=age))
    return compare(
        d, now, age, *args, extension=partial(evaluate, now=now, with_time=True, extension=fn), all_pairs=True
    )


if __name__ == "__main__":
    main(extension=run)
