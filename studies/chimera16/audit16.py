"""Separate fixed-model sensitivity to assignments from effects of retraining."""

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
    _, groups = windows(dev, h)
    quiet = dev[groups["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    rows = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        cache = np.load(OUT / f"audit-{split}.npz")
        winner, probe = cache["winner"], cache["probe"]
        assert winner.shape == (3, 6, len(dev)) and probe.shape == (4, 6, len(dev))
        for i, k in enumerate(["person", "peer"]):
            old = np.load(OUT / f"social-{split}-{k}.npy")
            print(split, k, "replication max deviation", abs(old - winner[i, :3]).max())
            np.testing.assert_allclose(old, winner[i, :3], atol=1e-4)
        p = {"base": base}
        for bank, ix in [("original", slice(0, 3)), ("fresh", slice(3, 6)), ("pooled", slice(None))]:
            actual, forward, reverse = winner[:, ix].mean(1)
            fixed, back, one, two = probe[:, ix].mean(1)
            for key, alt in dict(
                refit=forward, reverse=reverse, fixed=fixed, back=back, firstside=one, secondside=two
            ).items():
                # The social term had coefficient 0.25 in bridge16. Hold the exchange term at zero.
                p[f"{bank}_{key}"] = np.clip(base + 0.25 * (actual - alt), 0, 1)
        for sample, frame in dict(
            all=dev, first=first, quiet=quiet, stable=dev[groups["stable"]], changed=dev[groups["changed"]]
        ).items():
            ix = dev.index.get_indexer(frame.index)
            assert (ix >= 0).all()
            w = weights(frame) if sample != "quiet" else np.full(len(frame), 1 / len(frame))
            y = frame.win.to_numpy()
            old = (base[ix] - y) ** 2
            for key, v in p.items():
                if key == "base":
                    continue
                new = (v[ix] - y) ** 2
                stats = score(v[ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(frame),
                        control="base",
                        recipe=key,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(frame, w, old - new),
                    )
                )
        np.savez(OUT / f"audit-{split}-local.npz", **p)
    table = pd.DataFrame(rows)
    assert len(table) == 180 and np.isfinite(table.select_dtypes("number")).all().all()
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-10)
    table.to_csv(OUT / "audit.csv", index=False)
    print(
        table[table["sample"].isin(["all", "first", "quiet"]) & table.recipe.str.endswith(("_refit", "_fixed"))]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
