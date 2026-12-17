"""Split the health exchange effect by plant status without changing the weights."""

import numpy as np
import pandas as pd
from checkinterpret16 import scale
from checkreplica16 import effects
from history16 import OUT, development, load_forecasts
from trail16 import PAIRS

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(dev)]
    y = dev.win.to_numpy()
    i, j = np.array(PAIRS).T
    live = h[:, -1, :, 5] > 0
    planted = h[:, -1, 0, 13] > 0
    hp = h[..., 5][:, [0, *range(8, 17)]]
    valid = live[:, i] & live[:, j] & (hp[:, :, i] != hp[:, :, j]).any(1)
    rows = []
    for profile in ("bind", "replica"):
        report = pd.read_csv(OUT / f"{profile}.csv")
        for split in ("teams", "maps"):
            delta = effects(split, profile)[:, 0]
            parts = np.load(OUT / f"rebuild-{split}-parts.npz")
            branch = np.load(OUT / f"{profile}-{split}-local.npy")[:, :, 0, 0].mean(0, dtype=float)
            ref = scale((parts["tree"] + parts["now"] + parts["early"] + branch) / 4)
            loss = (ref[:, None] - delta - y[:, None]) ** 2 - (ref - y)[:, None] ** 2
            for side, group in [("T", i < 5), ("CT", i >= 5)]:
                mask = valid & group
                use = mask.any(1)
                w = weights(dev[use])
                gain = (loss * mask).sum(1)[use] / mask.sum(1)[use]
                target = report[(report.split == split) & (report.side == side) & (report.group == "health")].iloc[0]
                assert mask.sum() == target.pairs
                np.testing.assert_allclose(w @ gain, target.gain, atol=1e-10)
                for phase, f in [("before", ~planted), ("after", planted)]:
                    rows.append(
                        dict(
                            profile=profile,
                            split=split,
                            side=side,
                            phase=phase,
                            windows=(use & f).sum(),
                            mass=w @ f[use],
                            **interval(dev[use], w, gain * f[use]),
                        )
                    )
    table = pd.DataFrame(rows)
    assert len(table) == 16
    table.to_csv(OUT / "phasebind.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
