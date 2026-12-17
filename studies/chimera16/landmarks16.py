"""Check profile adjustments without using elapsed-to-end information for sample weighting."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main(content):
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    active = (h[: len(dev), -1, :, 5] > 0).sum(1)
    keys = ["series", "demo", "round"]

    def first(mask):
        return dev[mask].sort_values("seconds").drop_duplicates(keys)

    phases = {"weighted": dev, "uniform": dev, "full": first(active == 10), "reduced": first(active < 10)}
    for second in [10, 25, 40, 55, 70, 85]:
        f = dev[dev.seconds == second]
        if f.series.nunique() == 16:
            assert not f.duplicated(keys).any()
            phases[str(second)] = f
    result = []
    for split in ["teams", "maps"]:
        sources = ["habitcheck", "content"] if content else ["habitcheck"]
        for source in sources:
            data = np.load(OUT / f"{source}-{split}-local.npz")
            p = data["base"]
            for bank in ["original", "fresh", "pooled"]:
                adj = data[bank + ("_rotation" if source == "habitcheck" else "_adjusted")]
                for sample, f in phases.items():
                    ix = f.index.to_numpy()
                    y = f.win.to_numpy()
                    ref = (p[ix] - y) ** 2
                    new = (adj[ix] - y) ** 2
                    w = np.full(len(f), 1 / len(f)) if sample == "uniform" else weights(f)
                    diff = adj[ix] - p[ix]
                    delta = 2 * (y - p[ix]) * diff - diff**2
                    np.testing.assert_allclose(delta, ref - new, atol=1e-10)
                    result.append(
                        dict(
                            split=split,
                            source=source,
                            bank=bank,
                            sample=sample,
                            windows=len(f),
                            reference=w @ ref,
                            brier=w @ new,
                            mean_abs_shift=w @ abs(diff),
                            **interval(f, w, delta),
                        )
                    )
    table = pd.DataFrame(result)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    for rec in table[table["sample"] == "weighted"].itertuples():
        prev = pd.read_csv(OUT / f"{rec.source}.csv")
        key = rec.bank + ("_rotation" if rec.source == "habitcheck" else "_adjusted")
        ref = prev[(prev.split == rec.split) & (prev["sample"] == "all") & (prev.recipe == key)]
        np.testing.assert_allclose(ref.gain.item(), rec.gain, atol=1e-9)
    print(table[(table.bank == "pooled") & (table.source == sources[-1])].round(7).to_string(index=False))
    if content:
        table.to_csv(OUT / "landmarks.csv", index=False)


if __name__ == "__main__":
    main("--test" not in sys.argv)
