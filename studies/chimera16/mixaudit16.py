"""Rebuild the projected mixture and check paired development winner scores.

Subset metrics balance series and rounds inside each subset. full_gain
retains the weights of the full sample, so contributions add by partition.
Series indices use sorted development series keys. Largest shifts rank
absolute paired forecast changes independently per comparison. Bootstrap
intervals resample series only on the complete 16-series development set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def calibration(prob, y, w):
    bins = np.minimum((prob * 10).astype(int), 9)
    return abs(np.bincount(bins, weights=w * (prob - y))).sum()


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid, 192)
    y = dev.win.to_numpy()
    w = weights(dev)
    series = pd.factorize(dev.series, sort=True)[0]
    maps = dev["map"].to_numpy()
    check = pd.read_csv(OUT / "projectmix.csv")
    records = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        support = np.clip(old + np.load(OUT / f"covervalue-{split}-support-local.npz")["change"].sum(1), 0, 1)
        q = np.load(OUT / f"gunearly-{split}-local.npz")["hidden"][:, :100].reshape(n, 50, 2)
        value = values(d, h, valid, full, split, n)
        effect = (value * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - old[:, None]
        early = np.load(OUT / f"projecthit-early-{split}-local.npz")
        late = np.load(OUT / f"projecthit-late-{split}-local.npz")["speed"][:, :50]
        delta = early["forward"][:, :50] - early["speed"][:, :50]
        p = np.clip(support + (delta * effect).sum(1) - delta.sum(1) * (late * effect).sum(1), 0, 1)
        ref = check[(check.split == split) & (check["mode"] == "forward") & (check.control == "all")].iloc[0]
        for key, b in (("incumbent", old), ("support", support)):
            gain = (b - y) ** 2 - (p - y) ** 2
            shift = abs(p - b)
            rank = np.argsort(np.argsort(-shift, kind="stable"), kind="stable")
            groups = {
                "all": np.ones(n, bool),
                "top10": rank < 10,
                "top100": rank < 100,
                "remaining": rank >= 100,
                "above_1pp": shift > 0.01,
                "up_to_1pp": shift <= 0.01,
            }
            groups.update({f"series_{k + 1:02d}": series == k for k in range(16)})
            groups.update({name: maps == name for name in sorted(set(maps))})
            by = {}
            for name, mask in groups.items():
                if not mask.any():
                    continue
                frame = dev[mask]
                wt = weights(frame)
                g = gain[mask]
                by[name] = w[mask] @ g
                stats = interval(dev, w, gain) if name == "all" else {}
                row = dict(
                    split=split,
                    control=key,
                    group=name,
                    windows=len(frame),
                    series=frame.series.nunique(),
                    rounds=len(frame.drop_duplicates(["series", "demo", "round"])),
                    reference=wt @ ((b[mask] - y[mask]) ** 2),
                    brier=wt @ ((p[mask] - y[mask]) ** 2),
                    gain=wt @ g,
                    full_gain=by[name],
                    lower=stats.get("lower"),
                    upper=stats.get("upper"),
                    improved=(pd.Series(wt * g).groupby(frame.series.to_numpy()).sum() > 0).sum(),
                    prior_ece=calibration(b[mask], y[mask], wt),
                    ece=calibration(p[mask], y[mask], wt),
                    prior_bias=wt @ (b[mask] - y[mask]),
                    bias=wt @ (p[mask] - y[mask]),
                    mean_shift=shift[mask].mean(),
                    largest_shift=shift[mask].max(),
                )
                if key == "support" and name == "all":
                    for field in ("gain", "brier", "lower", "upper", "ece", "improved"):
                        np.testing.assert_allclose(row[field], ref[field], atol=1e-12, rtol=0)
                records.append(row)
            for partition in (
                set(maps),
                [k for k in by if k.startswith("series_")],
                ["top100", "remaining"],
                ["above_1pp", "up_to_1pp"],
            ):
                np.testing.assert_allclose(sum(by[k] for k in partition), by["all"], atol=1e-12)
    t = pd.DataFrame(records)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t[t.group == "all"].round(7).to_string(index=False))
    print(t.pivot(index="group", columns=["split", "control"], values="full_gain").mul(1e6).round(1))
    t.to_csv(Path(__file__).with_name("development") / "mixaudit.csv", index=False)


if __name__ == "__main__":
    main()
