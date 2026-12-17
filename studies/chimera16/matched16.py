"""Restrict frozen exchanges to players sharing the same event history and similar positions."""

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
    src = np.full((len(h), 10, 10, 2), -1, np.int8)
    x = response(h, sources=src)[..., :14].mean(2)
    live = h[:, -1, :, 5] > 0
    i, j = np.array(PAIRS).T
    valid = live[:, i] & live[:, j] & (x[:, i] != x[:, j]).any(2)
    matched = valid & (src[:, i] == src[:, j]).all((2, 3))
    gap = np.linalg.norm(h[:, -1, i, :3] - h[:, -1, j, :3], axis=2)
    close = matched & (gap <= 600)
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
        for side, mask in [
            ("different", valid & ~matched),
            ("same", matched),
            ("near", close),
            ("far", matched & ~close),
        ]:
            use = mask.any(1)
            w = weights(dev[use])
            better = (p[:, 1:] - dev.win.to_numpy()[:, None]) ** 2 - (p[:, :1] - dev.win.to_numpy()[:, None]) ** 2
            gain = (better * mask).sum(1)[use] / mask.sum(1)[use]
            rows.append(
                dict(
                    split=split,
                    group=side,
                    windows=int(use.sum()),
                    pairs=int(mask.sum()),
                    mean_abs=np.abs(delta[mask]).mean(),
                    p95_abs=np.quantile(np.abs(delta[mask]), 0.95),
                    unanimous=agree[mask].mean(),
                    **interval(dev[use], w, gain),
                )
            )
    table = pd.DataFrame(rows)
    assert len(table) == 8 and np.isfinite(table.select_dtypes("number")).all().all()
    original = pd.read_csv(OUT / "interpret.csv")
    for split, sub in table.groupby("split"):
        total = original[(original.split == split) & (original.side == "both")].iloc[0]
        for keys in (["different", "same"], ["different", "near", "far"]):
            part = sub[sub.group.isin(keys)]
            assert part.pairs.sum() == total.pairs
            for metric in ["unanimous", "mean_abs"]:
                np.testing.assert_allclose(np.average(part[metric], weights=part.pairs), total[metric])
    table.to_csv(OUT / "matched.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
