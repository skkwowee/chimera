"""Audit whether large support forecast shifts occur during imminent fights.

Rank windows by absolute paired winner shifts. The dominant pair has the
largest absolute pre-clipping contribution to that comparison. Shared sight
requires both an attacker and at least one teammate to have a geometric
sight proxy to the victim at the cut. Realized shared sight is measured only
for unique first firearm damage, regardless of earlier utility damage.
Future times are diagnostic labels and never used to produce forecasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import DEST, OUT, development, load_forecasts
from order16 import weights


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    w = weights(dev)
    y = dev.win.to_numpy()
    live = h[:n, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    guns = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, I, J, 0]
    first = np.where(valid & (guns > 0), guns, 999).min(1)
    openings = valid & (guns == first[:, None])
    unique = openings.sum(1) == 1
    assert unique.sum() == 3816
    when = np.load(OUT / "outcomes-local.npz")["when"][:n]
    death = np.where(when > 0, when, 999).min(1)
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -1].astype(bool)
    fired = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1] > 0
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    side = np.arange(10) // 5
    seen = seen & (side[:, None] != side)
    shared = seen[:, I, J] & (seen.sum(1)[:, J] >= 2)
    realized = unique & (shared & openings).any(1)
    rows = []
    checks = pd.read_csv(OUT / "coverroles.csv")
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        source = np.load(OUT / f"covervalue-{split}-support-local.npz")["change"]
        np.testing.assert_allclose(source, np.load(OUT / f"coverroles-{split}-support-local.npz")["change"], atol=1e-10)
        p = np.clip(pred + source.sum(1), 0, 1)
        for ref in ("pooled", "drop_ally_sees_victim"):
            file = "covervalue" if ref == "pooled" else "coverroles"
            ctrl = np.load(OUT / f"{file}-{split}-{ref}-local.npz")["change"]
            b = np.clip(pred + ctrl.sum(1), 0, 1)
            shift = abs(p - b)
            gain = w * ((b - y) ** 2 - (p - y) ** 2)
            if ref != "pooled":
                sel = checks[(checks.split == split) & (checks.pair == "actual")].set_index("mode")
                np.testing.assert_allclose(gain.sum(), sel.loc[ref, "brier"] - sel.loc["support", "brier"], atol=1e-12)
            rank = np.argsort(np.argsort(-shift, kind="stable"), kind="stable")
            e = np.abs(source - ctrl).argmax(1)
            rid = np.arange(n)
            a, bv = I[e], J[e]
            active = shift > 1e-10
            assert valid[rid, e][active].all()
            flags = dict(
                gun_0_250ms=first <= 16,
                gun_250_500ms=(first > 16) & (first <= 32),
                gun_500_3000ms=(first > 32) & (first <= 192),
                gun_3000_5000ms=(first > 192) & (first <= 320),
                no_gun=first > 320,
                death_0_250ms=death <= 16,
                death_250_500ms=(death > 16) & (death <= 32),
                death_later_or_none=death > 32,
                prior_contact=contact.any((1, 2)),
                prior_fire=fired.any(1),
                shared_any=shared.any(1),
                shared_first_gun=realized,
                unshared_first_gun=unique & ~realized,
                tied_or_no_gun=~unique,
                shared_dominant=shared[rid, e] & active,
                dominant_fire=fired[rid, a] & active,
                dominant_contact=(contact[rid, a, bv] | contact[rid, bv, a]) & active,
                dominant_death_500ms=active
                & (((when[rid, a] > 0) & (when[rid, a] <= 32)) | ((when[rid, bv] > 0) & (when[rid, bv] <= 32))),
                dominant_first_gun=active & unique & openings[rid, e],
            )
            for selection, mask in dict(
                all=rank < n, top10=rank < 10, top100=rank < 100, remaining=rank >= 100
            ).items():
                row = dict(
                    split=split,
                    control=ref,
                    selection=selection,
                    windows=mask.sum(),
                    series=dev.series[mask].nunique(),
                    full_gain=gain[mask].sum(),
                    mean_abs_shift=shift[mask].mean(),
                )
                for key, flag in flags.items():
                    row[key] = (mask & flag).sum()
                    row[key + "_gain"] = gain[mask & flag].sum()
                rows.append(row)
    t = pd.DataFrame(rows)
    for fields in (list(flags)[:5], list(flags)[5:8], ["shared_first_gun", "unshared_first_gun", "tied_or_no_gun"]):
        np.testing.assert_array_equal(t[fields].sum(axis=1), t.windows)
        np.testing.assert_allclose(t[[k + "_gain" for k in fields]].sum(axis=1), t.full_gain, atol=1e-12)
    print(
        t[t.selection.isin(["top10", "top100"])][["split", "control", "selection", "full_gain", *flags]].to_string(
            index=False
        )
    )
    t.to_csv(Path(__file__).with_name("development") / "coverfast.csv", index=False)


if __name__ == "__main__":
    main()
