"""Check complementary effects of the fixed tie adjustment and profile contrast."""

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
    live = (h[: len(dev), -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    tie = (live[:, 0] == live[:, 1]) & (live[:, 0] < 5) & (h[: len(dev), -1, 0, 13] == 0)
    tied = dev[tie]
    first = tied.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split in ["teams", "maps"]:
        profiles = np.load(OUT / f"content-{split}-local.npz")
        base = profiles["base"]
        factor = np.where(tie, 0.5, 1.0)
        p = {"base": base, "ties": 0.5 + factor * (base - 0.5)}
        np.testing.assert_allclose(p["ties"], np.load(OUT / f"ties-{split}-local.npz")["gated"], atol=1e-9)
        pairs = [("base", "ties")]
        for bank in ("original", "fresh", "pooled"):
            alt = profiles[bank + "_adjusted"]
            p[bank] = 0.5 + factor * (alt - 0.5)
            np.testing.assert_allclose(p[bank] - p["ties"], factor * (alt - base), atol=1e-10)
            pairs.extend([("base", bank), ("ties", bank)])
        np.savez(OUT / f"combine-{split}-local.npz", **p)
        for sample, f in dict(
            all=dev, tied=tied, tiedfirst=first, stable=dev[g["stable"]], changed=dev[g["changed"]]
        ).items():
            ix = f.index.to_numpy()
            w = weights(f)
            y = f.win.to_numpy()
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
                        **interval(f, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 70 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / "combine.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
