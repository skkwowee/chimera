"""Verify complementary exchanges and measure player-resource assignment sensitivity."""

import numpy as np
import pandas as pd
import torch
from bind16 import GROUPS
from checkinterpret16 import scale
from history16 import OUT, development, load_forecasts
from trail16 import PAIRS

# isort: split
from coordinate14 import no_map
from firstweight15 import interval
from swing15 import weights


def main(profile="bind"):
    torch.set_num_threads(2)
    dev, _, _ = load_forecasts()
    d, h, r, _ = development()
    n = len(dev)
    _, x, alive = no_map(d.iloc[:n].assign(win=-1), h[:n], r[:n], "cpu")
    z = x[:, -5:].numpy()
    live = alive.numpy()
    i, j = np.array(PAIRS).T
    rows = []
    for split in ["teams", "maps"]:
        bank = np.load(OUT / f"{profile}-{split}-local.npy")
        assert bank.shape == (3, n, 5, 21)
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        others = parts["tree"] + parts["now"] + parts["early"]
        ref = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"]
        if profile == "replica":
            fitted = np.load(OUT / f"replica-{split}-fitted.npy")
            np.testing.assert_allclose(bank[:, :, 0, 0], fitted, atol=0.002)
            ref = scale((fitted.mean(0) + others) / 4)
        np.testing.assert_allclose(bank[:, :, 2], bank[:, :, 3], atol=2e-6, rtol=0)
        np.testing.assert_allclose(
            bank[:, :, 4], np.broadcast_to(bank[:, :, 4, :1], bank[:, :, 4].shape), atol=2e-6, rtol=0
        )
        for g, (name, cols) in enumerate(list(GROUPS.items())[:3]):
            u = z[..., cols]
            valid = live[:, i] & live[:, j] & (u[:, :, i] != u[:, :, j]).any((1, 3))
            v = bank[:, :, g].astype(float)
            p = scale((v.mean(0) + others[:, None]) / 4)
            np.testing.assert_allclose(p[:, 0], ref, atol=0.001)
            print(split, name, "max ensemble precision shift", np.abs(p[:, 0] - ref).max())
            delta = p[:, :1] - p[:, 1:]
            np.testing.assert_allclose(delta[~valid], 0, atol=1e-6)
            seed = v[:, :, :1] - v[:, :, 1:]
            agree = (seed > 0).all(0) | (seed < 0).all(0)
            loss = (p - dev.win.to_numpy()[:, None]) ** 2
            gain = loss[:, 1:] - loss[:, :1]
            for side, mask in [("both", valid), ("T", valid & (i < 5)), ("CT", valid & (i >= 5))]:
                use = mask.any(1)
                w = weights(dev[use])
                benefit = (gain * mask).sum(1)[use] / mask.sum(1)[use]
                rows.append(
                    dict(
                        split=split,
                        group=name,
                        side=side,
                        windows=int(use.sum()),
                        pairs=int(mask.sum()),
                        mean_abs=np.abs(delta[mask]).mean(),
                        p95_abs=np.quantile(np.abs(delta[mask]), 0.95),
                        unanimous=agree[mask].mean(),
                        **interval(dev[use], w, benefit),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 18 and np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(OUT / f"{profile}.csv", index=False)
    print(table[table.side == "both"].to_string(index=False))


if __name__ == "__main__":
    main()
