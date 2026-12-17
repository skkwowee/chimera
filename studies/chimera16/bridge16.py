"""Can pre-specified adjustments to a stronger forecast carry individual player information?"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, m = load_forecasts()
    _, h, _, _ = development()
    _, groups = windows(dev, h)
    quiet = dev[groups["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split in ["teams", "maps"]:
        base = (
            m["candidate"]["win"][:, 1].astype(float)
            if split == "teams"
            else np.load(DEST / "widepoolmaps-moving.npy").mean(0)
        )
        p = {"base": base}
        for mode in ["person", "state", "team", "peer"]:
            forecasts = np.stack([np.load(OUT / f"{k}-{split}-{mode}.npy").mean(0) for k in ["exchange", "social"]])
            p[mode] = 0.75 * base + 0.25 * forecasts.mean(0)
            if mode != "person":
                p["delta_" + mode] = np.clip(base + 2 * (p["person"] - p[mode]), 0, 1)
        pairs = [("base", k) for k in p if k != "base"] + [(k, "person") for k in ["state", "team", "peer"]]
        for sample, frame in dict(
            all=dev, first=first, quiet=quiet, stable=dev[groups["stable"]], changed=dev[groups["changed"]]
        ).items():
            ix = dev.index.get_indexer(frame.index)
            assert (ix >= 0).all()
            w = weights(frame) if sample != "quiet" else np.full(len(frame), 1 / len(frame))
            y = frame.win.to_numpy()
            for a, b in pairs:
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(frame),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(frame, w, old - new),
                    )
                )
        np.savez(OUT / f"bridge-{split}-local.npz", **p)
    table = pd.DataFrame(rows)
    assert len(table) == 100 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-10)
    table.to_csv(OUT / "bridge.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
