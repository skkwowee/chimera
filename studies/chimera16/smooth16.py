"""Recursively smooth past forecasts only across unchanged health and objective states."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    prev, g = windows(dev, h)
    f = h[: len(dev), 6:]
    same = g["stable"] & (f[:, :, :, 5] == f[:, 0:1, :, 5]).all((1, 2)) & (f[:, :, 0, 13] == f[:, 0:1, 0, 13]).all(1)
    motion = np.linalg.norm(f[:, -1, :, :3] - f[:, 0, :, :3], axis=-1) * (f[:, -1, :, 5] > 0)
    order = np.argsort(dev.seconds.to_numpy())
    linked = prev >= 0
    assert (dev.seconds.to_numpy()[prev[linked]] < dev.seconds.to_numpy()[linked]).all()
    rows = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"combine-{split}-local.npz")["base"].astype(float)
        p = {"base": base}
        pairs = []
        for name, alpha in dict(
            half=0.5 * same,
            fast=0.5 * same * np.exp(-motion.max(1) / 500),
            mean=0.5 * same * np.exp(-motion.sum(1) / 2000),
            quiet=0.5 * g["quiet"],
        ).items():
            assert not alpha[~linked].any()
            q = base.copy()
            for i in order:
                if alpha[i]:
                    q[i] += alpha[i] * (q[prev[i]] - base[i])
            np.testing.assert_array_equal(q[~same], base[~same])
            np.testing.assert_allclose(q[linked], (base + alpha * (q[prev] - base))[linked])
            p[name] = q
            pairs.append(("base", name))
        np.savez(OUT / f"smooth-{split}-local.npz", **p)
        for sample, fdata in dict(all=dev, stable=dev[g["stable"]], other=dev[g["other"]]).items():
            ix = fdata.index.to_numpy()
            w = weights(fdata)
            y = fdata.win.to_numpy()
            for a, b in pairs:
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(fdata, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 24 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / "smooth.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
