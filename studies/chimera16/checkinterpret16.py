"""Audit exchange sensitivity across seeds and export anonymous local player summaries."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from interpret16 import PAIRS
from response16 import response

# isort: split
from firstweight15 import interval
from swing15 import weights


def scale(x):
    return x**0.9 / (x**0.9 + (1 - x) ** 0.9)


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(dev)]
    x = response(h)[..., :14].mean(2)
    live = h[:, -1, :, 5] > 0
    i, j = np.array(PAIRS).T
    valid = live[:, i] & live[:, j] & (x[:, i] != x[:, j]).any(2)
    rows = []
    for split in ("teams", "maps"):
        v = np.load(OUT / f"interpret-{split}-local.npy").astype(float)
        assert v.shape == (3, len(dev), 21)
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        others = parts["tree"] + parts["pool"] + parts["early"]
        p = scale((v.mean(0) + others[:, None]) / 4)
        np.testing.assert_allclose(p[:, 0], np.load(OUT / f"rebuild-{split}-local.npz")["mix_person"], atol=1e-7)
        delta = p[:, :1] - p[:, 1:]
        np.testing.assert_allclose(delta[~valid], 0, atol=1e-7)
        seed = v[:, :, :1] - v[:, :, 1:]
        agree = (seed > 0).all(0) | (seed < 0).all(0)
        # Pair-level effects belong to both participants and are not additive.
        for side, mask in [("both", valid), ("T", valid & (i < 5)), ("CT", valid & (i >= 5))]:
            use = mask.any(1)
            w = weights(dev[use])
            better = (p[:, 1:] - dev.win.to_numpy()[:, None]) ** 2 - (p[:, :1] - dev.win.to_numpy()[:, None]) ** 2
            gain = (better * mask).sum(1)[use] / mask.sum(1)[use]
            rows.append(
                dict(
                    split=split,
                    side=side,
                    windows=int(use.sum()),
                    pairs=int(mask.sum()),
                    mean_abs=np.abs(delta[mask]).mean(),
                    p95_abs=np.quantile(np.abs(delta[mask]), 0.95),
                    unanimous=agree[mask].mean(),
                    **interval(dev[use], w, gain),
                )
            )
        player = []
        for k in range(10):
            mask = valid & ((i == k) | (j == k))
            ix = np.flatnonzero(mask.any(1))
            cols = np.argmax(np.where(mask, np.abs(delta), -1), axis=1)[ix]
            player.append(
                pd.DataFrame(
                    dict(
                        window=ix,
                        slot=k,
                        partner=np.where(i[cols] == k, j[cols], i[cols]),
                        original=p[ix, 0],
                        swapped=p[ix, cols + 1],
                        unanimous=agree[ix, cols],
                        mean_abs=(mask * np.abs(delta)).sum(1)[ix] / mask.sum(1)[ix],
                    )
                )
            )
        pd.concat(player).sort_values(["window", "slot"]).to_csv(
            OUT / f"interpret-{split}-players-local.csv", index=False
        )
    table = pd.DataFrame(rows)
    assert len(table) == 6 and np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(OUT / "interpret.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
