"""Opening-clock geometric sight history. Development spectator use only."""

from functools import partial

import numpy as np
import pandas as pd
from worldfreshduel16 import OUT, assess, compare, evaluate, main, score, test
from worldpreaim16 import OFF, ROOT, degrees, rays


def load_poses(d, now, age):
    poses = np.empty((len(d), 5, *now.shape[1:]), dtype=now.dtype)
    assert list(OFF[:5]) == [-32, -16, -8, -1, 0]
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            keys = pd.MultiIndex.from_arrays([z["r"], z["t"]])
            target = pd.MultiIndex.from_arrays([d.trigger_row.iloc[ix], d.trigger_tick.iloc[ix]])
            take = np.flatnonzero(keys.isin(target))
            assert len(take) == len(ix)
            sel = take[keys[take].get_indexer(target)]
            assert keys[sel].equals(target)
            poses[ix] = z["x"][sel, :5]
    np.testing.assert_array_equal(poses[:, -1], now)
    assert (age >= 32).all()
    return poses


def history(d, group, left, right, x, fresh, tick, *, now, age):
    poses = load_poses(d, now, age)
    frames = []
    complete = ((poses[group, :, left, 5] > 0) & (poses[group, :, right, 5] > 0)).all(1)
    print("missing pair histories", (~complete).sum())
    for j, offset in enumerate(OFF[:5]):
        pose = poses[:, j]
        vis, smoke = rays(d, pose, (age + offset) / 64)
        aim = np.exp(-degrees(pose) / 16)
        edges = []
        for a, b in [(left, right), (right, left)]:
            clear = (vis & ~smoke)[group, a, b]
            aligned = aim[group, a, b]
            edges.append(np.c_[clear, aligned, clear * aligned])
        frames.append(np.stack(edges, axis=1))
    data = np.stack(frames, axis=1)
    data[~complete] = 0

    def features(z):
        line = z[:, :, :, 0] > 0
        seen = np.maximum.accumulate(line, axis=1)
        gap = (seen & ~line).any(1)
        regained = gap & line[:, -1]
        held = line.all(1)
        states = np.stack([held, regained, ~seen[:, -2] & line[:, -1], seen[:, -2] & ~line[:, -1]], axis=-1)
        return np.c_[
            states.sum(1), z[:, :-1].max(2).reshape(len(z), -1), z[:, :-1].min(2).reshape(len(z), -1)
        ], states.any(1)

    ordered, states = features(data)
    rows = []
    for name, mask in zip(["held", "regained", "new", "lost"], states.T, strict=True):
        sel = mask & fresh
        rows.append(
            dict(
                state=name,
                pairs=sel.sum(),
                hits=(sel & (tick < 99)).sum(),
                timely=(sel & (tick >= 32) & (tick < 99)).sum(),
            )
        )
    print(rows)
    pd.DataFrame(rows).to_csv(OUT / "worldsightgap16_states.csv", index=False)
    shuffle = np.random.default_rng(16).random((len(d), 4)).argsort(1)
    alt = data.copy()
    alt[:, :4] = data[np.arange(len(data))[:, None], shuffle[group]]
    return dict(ordered=ordered, shuffled=features(alt)[0], unordered=data[:, :4].mean(1).max(1))


def bridge(*args, first, experiment):
    fn = partial(score, experiment=experiment, output="worldsightgap16_scores.csv")
    return test(*args, first=first, extension=partial(assess, first=first, extension=fn))


def run(d, now, age, *args):
    fn = partial(bridge, experiment=partial(history, now=now, age=age))
    return compare(
        d, now, age, *args, extension=partial(evaluate, now=now, with_time=True, extension=fn), all_pairs=True
    )


if __name__ == "__main__":
    main(extension=run)
