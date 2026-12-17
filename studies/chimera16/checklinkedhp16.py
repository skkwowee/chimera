"""Compare all health interventions on exactly the same active teammate pairs."""

import sys

import numpy as np
import pandas as pd
from checkinterpret16 import scale
from history16 import OUT, development, load_forecasts
from hpclock16 import GROUPS as CLOCK
from linkedhp16 import GROUPS
from trail16 import PAIRS

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    clock = "--clock" in sys.argv
    profile, reference, idx, control = (
        ("hpclock", "linkedhp", 4, "changes") if clock else ("linkedhp", "bind", 0, "original")
    )
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(dev)]
    hp = h[..., 5][:, [0, *range(8, 17)]]
    i, j = np.array(PAIRS).T
    live = hp[:, -1] > 0
    valid = live[:, i] & live[:, j] & (hp[:, :, i] != hp[:, :, j]).any(1)
    before = h[:, -1, 0, 13] == 0
    y = dev.win.to_numpy()[:, None]
    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-local.npy")
        np.testing.assert_allclose(
            bank[:, :, idx], np.load(OUT / f"{reference}-{split}-local.npy")[:, :, idx], atol=1e-6, rtol=0
        )
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        others = parts["now"] + parts["tree"] + parts["early"]
        for k, label in enumerate(CLOCK if clock else GROUPS):
            v = bank[:, :, k].astype(float)
            p = scale((v.mean(0) + others[:, None]) / 4)
            delta = p[:, :1] - p[:, 1:]
            np.testing.assert_allclose(delta[~valid], 0, atol=1e-6)
            gain = (p[:, 1:] - y) ** 2 - (p[:, :1] - y) ** 2
            seeds = v[:, :, :1] - v[:, :, 1:]
            agree = (seeds > 0).all(0) | (seeds < 0).all(0)
            for side, m in [("CT", i >= 5), ("T", i < 5)]:
                mask = valid & m
                use = mask.any(1)
                w = weights(dev[use])
                benefit = (gain * mask).sum(1)[use] / mask.sum(1)[use]
                for stage, phase in [("before", before), ("after", ~before)]:
                    eligible = mask & phase[:, None]
                    rows.append(
                        dict(
                            split=split,
                            group=label,
                            side=side,
                            phase=stage,
                            windows=(use & phase).sum(),
                            pairs=eligible.sum(),
                            mean_abs=np.abs(delta[eligible]).mean(),
                            unanimous=agree[eligible].mean(),
                            **interval(dev[use], w, benefit * phase[use]),
                        )
                    )
    table = pd.DataFrame(rows)
    old = pd.read_csv(OUT / ("linkedhp.csv" if clock else "phasebind.csv"))
    old = old[old.group == "changes"] if clock else old[old.profile == "bind"]
    keys = ["split", "side", "phase"]
    np.testing.assert_allclose(
        table[table.group == control].set_index(keys).sort_index().gain,
        old.set_index(keys).sort_index().gain,
        atol=1e-9,
    )
    assert len(table) == 40 and np.isfinite(table.select_dtypes("number")).all().all()
    print(table[(table.side == "CT") & (table.phase == "before")].to_string(index=False))
    table.to_csv(OUT / f"{profile}.csv", index=False)


if __name__ == "__main__":
    main()
