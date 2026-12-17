"""Do improvements in player risk survive aggregation to each side and their difference?"""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from relative16 import MODES
from reliability16 import score
from scipy.special import expit, logit

# isort: split
from firstweight15 import interval
from swing15 import weights


def forecasts(split, difference):
    if difference:
        from difference16 import MODES as modes

        x = np.load(OUT / f"differenceevents-{split}.npy")
        plain = np.load(OUT / f"conceptevents-{split}.npy")[0]
        return {
            "person": x[0],
            "plain": plain,
            "sides": x[modes.index("sides")],
            "sum": x[modes.index("sum")],
            "state": x[modes.index("state")],
        }
    x = np.load(OUT / f"relativeevents-{split}.npy")
    return {mode: x[MODES.index(mode)] for mode in ("person", "raw", "state", "peer")}


def main(difference=False):
    prefix = "contrast" if difference else "risk"
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, g = windows(dev, h)
    quiet = dev[g["quiet"]]
    first = quiet.sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    cache = np.load(OUT / "relativeevents-local.npz")
    if difference:
        for name in ("difference", "concept"):
            other = np.load(OUT / f"{name}events-local.npz")
            for k in ("label", "valid"):
                np.testing.assert_array_equal(cache[k], other[k])
    valid = cache["valid"]
    live = h[: len(dev), -1, :, 5] > 0
    linked = valid.any(1)
    np.testing.assert_array_equal(valid, live & linked[:, None])
    frame = dev[linked]
    w = weights(frame)
    rows = []
    count = []
    for split in ["teams", "maps"]:
        base = np.load(OUT / f"bridge-{split}-local.npz")["base"]
        pred = {k: v.astype(float) for k, v in forecasts(split, difference).items()}
        p = {"base": base}
        for j, key in [(2, "health"), (3, "inactive")]:
            truth = cache["label"][:, :, j]

            def summarize(v):
                total = (v * live).reshape(-1, 2, 5).sum(2)
                return {"individual": v, "sides": total, "difference": total[:, 0] - total[:, 1]}

            def losses(values, actual):
                diff = (values["individual"] - actual["individual"]) ** 2
                return {
                    "individual": (diff * live).sum(1) / live.sum(1),
                    "sides": ((values["sides"] - actual["sides"]) ** 2).mean(1),
                    "difference": (values["difference"] - actual["difference"]) ** 2,
                }

            actual = summarize(truth)
            full = summarize(pred["person"][:, :, j])
            new = losses(full, actual)
            for ctrl in list(pred)[1:]:
                alt = summarize(pred[ctrl][:, :, j])
                old = losses(alt, actual)
                for level in old:
                    a, b = old[level][linked], new[level][linked]
                    count.append(
                        dict(
                            split=split,
                            event=key,
                            level=level,
                            control=ctrl,
                            windows=len(a),
                            reference=w @ a,
                            mse=w @ b,
                            **interval(frame, w, a - b),
                        )
                    )
                # +1 predicted additional T loss relative to CT lowers T log odds by 0.5.
                delta = full["difference"] - alt["difference"]
                p[key + "_" + ctrl] = expit(logit(base.clip(1e-7, 1 - 1e-7)) - 0.5 * delta)
        np.savez(OUT / f"{prefix}-{split}-local.npz", **p)
        for sample, f in dict(
            all=dev, first=first, quiet=quiet, stable=dev[g["stable"]], changed=dev[g["changed"]]
        ).items():
            ix = dev.index.get_indexer(f.index)
            wt = weights(f) if sample != "quiet" else np.full(len(f), 1 / len(f))
            y = f.win.to_numpy()
            old = (base[ix] - y) ** 2
            for k, v in p.items():
                if k == "base":
                    continue
                new = (v[ix] - y) ** 2
                stats = score(v[ix], y, wt)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(f),
                        control="base",
                        recipe=k,
                        reference=wt @ old,
                        brier=wt @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(f, wt, old - new),
                    )
                )
    for records, name, metric, n in [
        (rows, prefix, "brier", 80 if difference else 60),
        (count, prefix + "counts", "mse", 48 if difference else 36),
    ]:
        t = pd.DataFrame(records)
        assert len(t) == n and np.isfinite(t.select_dtypes("number")).all().all()
        np.testing.assert_allclose(t.reference - t[metric], t.gain, atol=1e-9)
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(
            t[t["sample"] == "all" if name == prefix else t.control == ("plain" if difference else "raw")]
            .round(6)
            .to_string(index=False)
        )


def verify_counts(difference=False):
    dev, _, _ = load_forecasts()
    cache = np.load(OUT / "relativeevents-local.npz")
    valid = cache["valid"]
    linked = valid.any(1)
    table = pd.read_csv(OUT / ("contrastcounts.csv" if difference else "riskcounts.csv"))
    assert (
        len(table) == (48 if difference else 36) and not table.duplicated(["split", "event", "level", "control"]).any()
    )
    for split in ("teams", "maps"):
        forecast = forecasts(split, difference)
        for row in table[table.split == split].itertuples():
            j = 2 if row.event == "health" else 3
            for mode, ref in [("person", row.mse), (row.control, row.reference)]:
                error = (forecast[mode][:, :, j].astype(float) - cache["label"][:, :, j]) * valid
                first = error[:, :5].sum(1)
                second = error[:, 5:].sum(1)
                side = (first**2 + second**2) / 2
                losses = dict(
                    sides=side,
                    difference=2 * (side - first * second),
                    individual=(error**2).sum(1) / valid.sum(1).clip(min=1),
                )
                f = dev[linked].assign(loss=losses[row.level][linked])
                assert len(f) == row.windows
                mse = f.groupby(["series", "demo", "round"]).loss.mean().groupby(level=0).mean().mean()
                np.testing.assert_allclose(mse, ref, atol=1e-9)
    print("Verified count metrics", len(table))


if __name__ == "__main__":
    main("--difference" in sys.argv)
    verify_counts("--difference" in sys.argv)
