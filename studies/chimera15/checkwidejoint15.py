"""Score spacing forecasts and winner changes on the same quiet observations."""

import sys

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights
from widejoint15 import MODES
from widest15 import targets


def main(check=False, modes=MODES, study="widejoint"):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    t = targets(d, h, r)[:n, 0]
    baseline = pd.read_csv(DEST / "widest.csv")
    rows = []
    for split, prefix in [("teams", study), ("maps", study + "maps")]:
        for sample, frame in dict(first=first, window=dev[q]).items():
            ix = dev.index.get_indexer(frame.index)
            w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
            losses = {}
            for j, seconds in enumerate((5, 10)):
                tree = np.load(DEST / f"widest-{split}-{seconds}-local.npz")
                table = baseline[
                    (baseline.split == split) & (baseline["sample"] == sample) & (baseline.horizon == seconds)
                ]
                truth = t[ix, j]
                assert (table.intact == (truth[:, 0, 5] < 0.5).sum()).all()
                for key, z in tree.items():
                    np.testing.assert_allclose(z[ix, :, 5], tree["moving"][ix, :, 5])
                    col = table.brier if key == "moving" else table[table.control == key].reference
                    err = ((z[ix] - truth) ** 2).sum(2).mean(1)
                    np.testing.assert_allclose(col.to_numpy(), w @ err)
                if check:
                    continue
                p = {k: np.load(DEST / f"{prefix}-local-{k}.npy")[ix, j].astype(float) for k in modes if k != "none"}
                p["tree"] = tree["moving"][ix]
                p["pooled"] = p["moving"].copy()
                p["pooled"][:, :, :5] = p["moving"][:, :, :5].mean(2, keepdims=True)
                losses[f"gap{seconds}"] = {k: ((z - truth) ** 2).sum(2).mean(1) for k, z in p.items()}
            if check:
                continue
            losses["win"] = {
                k: (np.load(DEST / f"{prefix}-{k}.npy").mean(0)[ix] - frame.win.to_numpy()) ** 2 for k in modes
            }
            for task, loss in losses.items():
                new = loss["moving"]
                for key, old in loss.items():
                    if key == "moving":
                        continue
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            task=task,
                            windows=len(ix),
                            control=key,
                            recipe="moving",
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    print("Verified all widest reference scores and intact counts")
    if not check:
        report = pd.DataFrame(rows)
        report.to_csv(DEST / f"{study}.csv", index=False)
        print(report[report["sample"] == "first"].round(6).to_string(index=False))


if __name__ == "__main__":
    if "--pool" in sys.argv:
        from widepool15 import MODES as pool_modes

        main(False, pool_modes, "widepool")
    else:
        main("--check" in sys.argv)
