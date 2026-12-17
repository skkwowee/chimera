"""Transfer the preplant defender health assignment contrast to the full ensemble."""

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
    _, g = windows(dev, h)
    from checkinterpret16 import scale
    from trail16 import PAIRS

    i, j = np.array(PAIRS).T
    hp = h[: len(dev), :, :, 5][:, [0, *range(8, 17)]]
    active = hp[:, -1] > 0
    valid = (
        (i >= 5)
        & active[:, i]
        & active[:, j]
        & (hp[:, :, i] != hp[:, :, j]).any(1)
        & (h[: len(dev), -1, 0, 13, None] == 0)
    )
    assert valid.sum() == 19768 and valid.any(1).sum() == 4994
    rows = []
    for split in ["teams", "maps"]:
        parts = np.load(OUT / f"rebuild-{split}-parts.npz")
        others = parts["tree"] + parts["early"] + parts["now"]
        base = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"]
        p = {"base": base}
        for name, profile, k in [
            ("original", "bind", 0),
            ("fresh", "replica", 0),
            ("linked", "linkedhp", 1),
            ("changes", "linkedhp", 4),
            ("level", "linkedhp", 3),
        ]:
            v = np.load(OUT / f"{profile}-{split}-local.npy")[:, :, k].mean(0, dtype=float)
            probs = scale((v + others[:, None]) / 4)
            diff = probs[:, :1] - probs[:, 1:]
            contrast = (diff * valid).sum(1) / valid.sum(1).clip(min=1)
            p[name] = np.clip(base + contrast, 0, 1)
            np.testing.assert_array_equal(p[name][~valid.any(1)], base[~valid.any(1)])
        pairs = [("base", name) for name in p]
        np.savez(OUT / f"amplify-{split}-local.npz", **p)
        for sample, fdata in dict(all=dev, stable=dev[g["stable"]], changed=dev[g["changed"]]).items():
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
    assert len(table) == 36 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / "amplify.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
