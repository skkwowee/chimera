"""Measure sensitivity to earlier round profiles with all fitted parameters frozen."""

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
    quiet = dev[g["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    nohistory = dev["round"].isin([1, 13]) | (dev["round"] > 24)
    rows = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        data = np.load(OUT / f"habitcheck-{split}.npz")
        winner, probe = data["winner"], data["probe"]
        assert winner.shape == (6, len(dev)) and probe.shape == (7, 6, len(dev))
        np.testing.assert_allclose(winner[:3], np.load(OUT / f"habit-{split}-person.npy"), atol=1e-5)
        for v in probe:
            np.testing.assert_allclose(winner[:, nohistory], v[:, nohistory], atol=1e-6)
        p = {"base": base}
        pairs = []
        for bank, ix in [("original", slice(3)), ("fresh", slice(3, 6)), ("pooled", slice(None))]:
            full = bank + "_aligned"
            p[full] = winner[ix].mean(0)
            for mode, v in zip(
                ["forward", "reverse", "firstside", "secondside", "zero", "uniform", "team"], probe, strict=True
            ):
                name = bank + "_" + mode
                p[name] = v[ix].mean(0)
                pairs.append((name, full))
            for key, ref in [
                ("rotation", (p[bank + "_forward"] + p[bank + "_reverse"]) / 2),
                ("removal", p[bank + "_zero"]),
            ]:
                name = bank + "_" + key
                p[name] = np.clip(base + 0.5 * (p[full] - ref), 0, 1)
                pairs.append(("base", name))
        np.savez(OUT / f"habitcheck-{split}-local.npz", **p)
        for sample, f in dict(
            all=dev, quiet=quiet, first=first, stable=dev[g["stable"]], changed=dev[g["changed"]]
        ).items():
            idx = f.index.to_numpy()
            w = weights(f) if sample != "quiet" else np.full(len(f), 1 / len(f))
            y = f.win.to_numpy()
            for a, b in pairs:
                old = (p[a][idx] - y) ** 2
                new = (p[b][idx] - y) ** 2
                stats = score(p[b][idx], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(idx),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(f, w, old - new),
                    )
                )
    t = pd.DataFrame(rows)
    assert len(t) == 270 and np.isfinite(t.select_dtypes("number")).all().all()
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-9)
    t.to_csv(OUT / "habitcheck.csv", index=False)
    print(t[(t["sample"] == "all") & (t.recipe.str.startswith("pooled"))].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
