"""Check fixed response contrasts against the incumbent only where histories are supported."""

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
    from dyad16 import recall

    _, g = windows(dev, h)
    x, v = recall(dev, h[: len(dev)])
    event = x[:, :, :, [0, 7]].any((1, 2, 3))
    support = (v[..., 6] > 0).any((1, 2, 3))
    assert not (support & ~event).any()
    rows = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"combine-{split}-local.npz")["base"].astype(float)
        p = {"base": base}
        pairs = [("base", "base")]
        for study, names, mask in [
            ("dyad", ["peer", "side", "current"], support),
            ("onset", ["peer", "static", "previous"], event),
        ]:
            full = np.load(OUT / f"{study}-{split}-person.npy").mean(0)
            for name in names:
                control = np.load(OUT / f"{study}-{split}-{name}.npy").mean(0)
                k = study + "_" + name
                p[k] = np.clip(base + 0.5 * mask * (full - control), 0, 1)
                np.testing.assert_array_equal(p[k][~mask], base[~mask])
                pairs.append(("base", k))
        np.savez(OUT / f"transfer-{split}-local.npz", **p)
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
    assert len(table) == 42 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / "transfer.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
