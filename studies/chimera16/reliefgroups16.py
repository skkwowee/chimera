"""Describe defender health exchanges by observed teammate movement after damage."""

import numpy as np
import pandas as pd
from checkinterpret16 import scale
from history16 import OUT, development, load_forecasts
from relief16 import support
from trail16 import PAIRS

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(dev)]
    hp = h[..., 5][:, [0, *range(8, 17)]]
    i, j = np.array(PAIRS).T
    live = hp[:, -1] > 0
    valid = (i >= 5) & live[:, i] & live[:, j] & (hp[:, :, i] != hp[:, :, j]).any(1)
    before = h[:, -1, 0, 13] == 0
    v = np.concatenate([support(f)[:, -1] for f in np.array_split(h, 32)])
    # At least one player had an observable post-hit interval.
    hit = np.maximum(v[:, i, 0], v[:, j, 0]) > 0
    closer = np.maximum(v[:, i, 8], v[:, j, 8]) >= 0.1
    assert not (closer & ~hit).any()
    recent = h[:, -2, :, 5] > h[:, -1, :, 5]
    latest = recent[:, i] | recent[:, j]
    old = ~hit & ~latest
    assert not ((h[:, 0, :, 5] > h[:, -1, :, 5])[:, i] & old & valid).any()
    assert not ((h[:, 0, :, 5] > h[:, -1, :, 5])[:, j] & old & valid).any()
    use = valid.any(1)
    w = weights(dev[use])
    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"linkedhp-{split}-local.npy")[:, :, 1].mean(0, dtype=float)
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        other = parts["tree"] + parts["early"] + parts["now"]
        p = scale((bank + other[:, None]) / 4)
        loss = (p - dev.win.to_numpy()[:, None]) ** 2
        diff = loss[:, 1:] - loss[:, :1]
        for group, g in dict(approach=closer, other=hit & ~closer, immediate=~hit & latest, prior=old).items():
            mask = valid & before[:, None] & g
            contribution = (mask * diff).sum(1)[use] / valid.sum(1)[use]
            rows.append(
                dict(
                    split=split,
                    group=group,
                    pairs=mask.sum(),
                    mass=w @ (mask.sum(1)[use] / valid.sum(1)[use]),
                    **interval(dev[use], w, contribution),
                )
            )
    table = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "linkedhp.csv")
    target = ref[(ref.group == "linked") & (ref.side == "CT") & (ref.phase == "before")].set_index("split")
    np.testing.assert_allclose(table.groupby("split").gain.sum(), target.sort_index().gain, atol=1e-10)
    assert (table.groupby("split").pairs.sum() == 19768).all()
    print(table.to_string(index=False))
    table.to_csv(OUT / "reliefgroups.csv", index=False)


if __name__ == "__main__":
    main()
