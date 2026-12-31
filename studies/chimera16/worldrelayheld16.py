"""Offline access ranking with a forecast-time opposing orientation discount."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelayfinish16 import damage
from worldrelayline16 import OUT, degrees, main, rays, read


def evaluate(d, clear, aligned, selections):
    named, incoming, _ = damage(d, unique=True)
    z = read()
    src, rows, idx = np.unique(d.source_row, return_index=True, return_inverse=True)
    f = d.iloc[rows].reset_index(drop=True)

    def pose(offset):
        return z["x"][src][:, z["off"] == 32 + offset][:, 0]

    now = pose(0)
    i, j = d.helper.to_numpy(), d.target.to_numpy()
    t = np.minimum(d.help_tick.to_numpy(), d.counter_tick.to_numpy())
    held = (degrees(now)[idx, j, i] <= 10) & (now[idx, j, 14] < 0.1)
    other = rotate(now[:, :, 5] > 0)
    assert (other[idx, j] != j).all()
    swap = now.copy()
    swap[:, :, 3:5] = now[np.arange(len(now))[:, None], other, 3:5]
    wrong = (degrees(swap)[idx, j, i] <= 10) & (now[idx, j, 14] < 0.1)
    clock = (z["tick"][src] + 32 - z["start"][src]) / 64

    def exposed(h):
        x = pose(h)
        wall, smoke = rays(f, x, clock + h / 64)
        return (
            wall[idx, i, j]
            & ~smoke[idx, i, j]
            & (x[idx, i, 14] < 0.1)
            & (t > h)
            & (d.exit_tick.to_numpy() > h)
            & ((x[:, :, 5] > 0).sum(1)[idx] == (now[:, :, 5] > 0).sum(1)[idx])
        )

    earlier = exposed(8)
    twice = clear & earlier
    late = named & (t > 16)
    back = incoming & (t > 16)
    labels = dict(
        clear=clear,
        aligned=aligned,
        twice=twice,
        late=late,
        back=back,
        joint=clear & late,
        reverse=clear & back,
        repeat_hit=twice & late,
        repeat_back=twice & back,
    )
    bins = []
    for title, mask in [("all", np.ones(len(d), bool)), ("held", held), ("away", ~held)]:
        bins.append(dict(group=title, n=mask.sum(), **{k: y[mask].sum() for k, y in labels.items()}))
    print(bins, flush=True)
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelayline16_replay.csv")
    output = []
    for (meta, best, prob), old in zip(selections, prior.itertuples(index=False), strict=True):
        assert (meta["split"], meta["task"], meta["model"]) == (old.split, old.task, old.model)
        assert labels[old.task][best].sum() == old.hits
        np.testing.assert_allclose(prob[best].sum(), old.expected, atol=1e-8)
        if old.task != "clear":
            continue
        for name, flag in [("original", np.zeros(len(d), bool)), ("held", held), ("swap", wrong)]:
            order = np.argsort(-prob * (1 - 0.5 * flag), kind="stable")
            top = order[np.sort(np.unique(d.key.to_numpy()[order], return_index=True)[1])][:50]
            if name == "original":
                np.testing.assert_array_equal(top, best)
            output.append(
                dict(
                    split=old.split,
                    model=old.model,
                    discount=name,
                    budget=len(top),
                    held=held[top].sum(),
                    **{k: y[top].sum() for k, y in labels.items()},
                )
            )
    pd.DataFrame(bins).to_csv(OUT / "worldrelayheld16_groups.csv", index=False)
    pd.DataFrame(output).to_csv(OUT / "worldrelayheld16_replay.csv", index=False)


if __name__ == "__main__":
    main(evaluate)
