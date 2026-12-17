"""Compare timing and movement controls without conditioning on future hits."""

import sys

import numpy as np
import pandas as pd
from convert16 import product
from firstrike16 import I, J, labels
from history16 import DEST, OUT, development, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    y = labels(live[:, I] & live[:, J])[:n].astype(float)
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any(1)
    same, back = past[:, I, J], past[:, J, I]
    category = same.astype(int) + 2 * back
    np.testing.assert_array_equal(np.bincount(category[y[:, :-1] == 1]), [1148, 212, 79, 67])
    masks = {"new": category == 0, "repeat": category == 1, "reply": category == 2, "both": category == 3}
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    sight = "--sight" in sys.argv
    utility = "--utility" in sys.argv
    detour = "--detour" in sys.argv
    retrace = "--retrace" in sys.argv
    for split in ("teams", "maps"):
        data = dict(np.load(OUT / f"renew-{split}-local.npz"))
        data["base"] = np.load(OUT / f"drawparts-{split}-local.npz")["no_social"]
        comparisons = {
            "clock": ["base"],
            "motion": ["base"],
            "both": ["base", "clock", "motion", "peer", "reverse", "inc", "social_only"],
        }
        if retrace:
            data = {"both": data["both"], **dict(np.load(OUT / f"retrace-{split}-local.npz"))}
            comparisons = {"base": ["both"], "retrace": ["base", "rotated", "both", "inc", "social_only"]}
        if detour:
            data = {
                "old": np.load(OUT / f"retrace-{split}-local.npz")["base"],
                **dict(np.load(OUT / f"detour-{split}-local.npz")),
            }
            comparisons = {
                "base": ["old"],
                "now": ["base", "old", "social_only"],
                "past": ["now"],
                "directed": ["base", "now", "past", "rotated", "inc", "social_only"],
            }
        if sight or utility:
            data = dict(np.load(OUT / f"sight-{split}-local.npz"))
            data["route"] = np.load(OUT / f"detour-{split}-local.npz")["directed"]
            comparisons = {"view": ["route"], "wall": ["view", "route", "rotated", "inc", "social_only"]}
            if utility:
                data.update(dict(np.load(OUT / f"obscure-{split}-local.npz")))
                comparisons = {
                    "smoke": ["wall"],
                    "flash": ["wall"],
                    "both": ["wall", "route", "smoke", "flash", "peer", "inc", "social_only"],
                }
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        z = np.load(OUT / f"conversion-{split}-local.npz")["social"]
        value = z[..., 1] * effect[:, J] + z[..., 2] * effect[:, I]
        old = np.load(OUT / f"convert-{split}-local.npz")
        losses = {}
        calibration = {}
        for key, p in data.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            q = p[:, :-1]
            assert q.min() >= 0 and q[~(live[:n, I] & live[:n, J])].max() < 1e-10
            forecast = np.clip(old["timing"] + ((q - product(q)) * value).sum(1), 0, 1)
            losses[key] = dict(pair=((p - y) ** 2).sum(1), winner=(forecast - win) ** 2)
            calibration[key] = dict(
                pair=score(1 - p[:, -1], 1 - y[:, -1], w)["ece"], winner=score(forecast, win, w)["ece"]
            )
            for task, mask in masks.items():
                diff = (q - y[:, :-1]) * mask
                losses[key][task] = (diff**2).sum(1) + diff.sum(1) ** 2
        for key, refs in comparisons.items():
            for ref in refs:
                for task, b in losses[key].items():
                    if ref in ("inc", "social_only"):
                        if task != "winner":
                            continue
                        a = (old[ref] - win) ** 2
                    else:
                        a = losses[ref][task]
                    rows.append(
                        dict(
                            split=split,
                            recipe=key,
                            task=task,
                            control=ref,
                            brier=w @ b,
                            reference=w @ a,
                            ece=calibration[key].get(task),
                            **interval(dev, w, a - b),
                        )
                    )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(
        t[(t.split == "maps") & ((t.task == "pair") | ((t.recipe == "both") & (t.control == "base")))]
        .round(7)
        .to_string(index=False)
    )
    t.to_csv(
        OUT
        / (
            "obscure.csv"
            if utility
            else "sight.csv"
            if sight
            else "detour.csv"
            if detour
            else "retrace.csv"
            if retrace
            else "renew.csv"
        ),
        index=False,
    )


if __name__ == "__main__":
    main()
