"""Audit support assignment against rotated, pooled and direct forecasts.

full_gain is the contribution using all original weights. gain rebalances
rounds and series inside each subset. Quiet uses the existing linked-window
definition. Active is linked and not quiet. Recent contact or spotting is
also reported separately. Top changes rank absolute paired prediction
differences without consulting labels, separately for each control.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts, windows
from order16 import interval, weights


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(d.iloc[:n][keys], dev[keys])
    y = dev.win.to_numpy()
    w = weights(dev)
    post = h[:n, -1, 0, 13] > 0
    groups = windows(dev, h)[1]
    quiet = groups["quiet"]
    linked = groups["linked"]
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any((1, 2, 3))
    seen = np.load(OUT / "spots-local.npy", mmap_mode="r")[:n, -1].any((1, 2))
    names = np.unique(dev["map"])
    masks = dict(
        all=np.ones(n, bool),
        preplant=~post,
        postplant=post,
        quiet=quiet,
        active=linked & ~quiet,
        unlinked=~linked,
        contact_or_spotted=contact | seen,
        no_contact_or_spot=~(contact | seen),
    )
    masks.update({name: dev["map"].to_numpy() == name for name in names})
    check = pd.read_csv(OUT / "covercheck.csv")
    records = []
    for split in ("teams", "maps"):
        base = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        pred = {}
        for key in ("support", "rotated", "pooled", "direct"):
            shift = np.load(OUT / f"covervalue-{split}-{key}-local.npz")["change"]
            pred[key] = np.clip(base + shift.sum(1), 0, 1)
        np.testing.assert_array_equal(pred["direct"], base)
        p = pred["support"]
        for key in ("rotated", "pooled", "direct"):
            b = pred[key]
            gain = (b - y) ** 2 - (p - y) ** 2
            shift = abs(p - b)
            rank = np.argsort(np.argsort(-shift, kind="stable"), kind="stable")
            subsets = dict(
                masks,
                top10=rank < 10,
                top100=rank < 100,
                remaining=rank >= 100,
                above_one_point=shift > 0.01,
                smaller=shift <= 0.01,
            )
            subset_gain = {}
            for name, mask in subsets.items():
                if not mask.any():
                    continue
                frame = dev[mask]
                wt = weights(frame)
                by = pd.Series(wt * gain[mask]).groupby(frame.series.to_numpy()).sum()
                stats = interval(frame, wt, gain[mask]) if len(by) == 16 else {}
                subset_gain[name] = w[mask] @ gain[mask]
                records.append(
                    dict(
                        split=split,
                        control=key,
                        group=name,
                        windows=mask.sum(),
                        rounds=len(frame.drop_duplicates(keys[:3])),
                        series=len(by),
                        improved=(by > 0).sum(),
                        reference=wt @ ((b[mask] - y[mask]) ** 2),
                        brier=wt @ ((p[mask] - y[mask]) ** 2),
                        gain=wt @ gain[mask],
                        full_gain=subset_gain[name],
                        lower=stats.get("lower"),
                        upper=stats.get("upper"),
                        mean_abs_shift=shift[mask].mean(),
                        max_abs_shift=shift[mask].max(),
                    )
                )
            for partition in (
                names,
                ["preplant", "postplant"],
                ["quiet", "active", "unlinked"],
                ["top100", "remaining"],
                ["above_one_point", "smaller"],
                ["contact_or_spotted", "no_contact_or_spot"],
            ):
                np.testing.assert_allclose(
                    sum(subset_gain.get(k, 0.0) for k in partition), subset_gain["all"], atol=1e-12
                )
            prior = check[(check.split == split) & (check["mode"] == "support") & (check.control == key)].iloc[0]
            np.testing.assert_allclose([subset_gain["all"], w @ ((p - y) ** 2)], [prior.gain, prior.brier], atol=1e-12)
    t = pd.DataFrame(records)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.pivot(index="group", columns=["split", "control"], values="full_gain").mul(1e6).round(1).to_string())
    t.to_csv(Path(__file__).with_name("development") / "coveraudit.csv", index=False)


if __name__ == "__main__":
    main()
