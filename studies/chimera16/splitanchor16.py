"""Loss of the sole local defender over three seconds, linked windows only.

The carrier-near and alternate destinations are fixed at cutoff. Require
no replacement at +3s when declaring a vacancy. Excess is observed T
wins or plants within ten seconds minus the pre-event OOF route forecast.
No attempt at causal identification. Linked windows have follow-up bias.
"""

import numpy as np
import pandas as pd
from forkmix16 import OUT, development, fit, folds, inputs, load_forecasts
from plantvalue16 import future_plant


def reference(d, h, n, use):
    ix, x = inputs(d, h)
    early = np.load(OUT / "objective-labels-local.npy")[:, :, 0]
    plant = early.any(1) | future_plant(d).astype(bool)
    pred = {}
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"forkmix-{split}-local.npz")
        np.testing.assert_array_equal(ix[ix < n], cache["ix"])
        q = np.full(len(d), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if len(b):
                q[ix[b]] = fit(x["both"], plant[ix], a, b)
        assert np.isfinite(q[use]).all()
        pred[split] = dict(win=cache["both"][use], plant=q[use])
    return pred, plant[use], ((early[use] > 0) & (early[use] <= 192)).any(1)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    data = np.load(OUT / "splitall-local.npz")
    pick = data["use"] < n
    use = data["use"][pick]
    before, after, live, shift = [data[key][pick] for key in ("before", "after", "live", "shift")]
    assert before.shape == after.shape == shift.shape == (len(use), 2, 5)
    initial = h[use, -1, 5:, 5] > 0
    assert not (live & ~initial).any()
    pred, plant, early = reference(d, h, n, use)
    death = np.load(OUT / "outcomes-local.npz")
    ticks = death["when"][use]
    lost = (ticks > 0) & (ticks <= 192)
    killer = death["who"][use, 5:]
    win = d.win.to_numpy()[use]
    cols = ["series", "demo", "round"]
    f = d.iloc[use]
    no_losses = ~lost.any(1)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[use, -1, :5, 0]
    c = inv.argmax(1)
    path = np.load(OUT / "forkpath-local.npz")["dist"][use, :, -1, :, 0]
    length = path[np.arange(len(c)), :, c]
    order = length.argsort(1)
    np.testing.assert_allclose(before, path[np.arange(len(c))[:, None], order, 5:], atol=0.001)
    rows = []
    for radius in (500, 750, 1000):
        for site, name in enumerate(["near", "far"]):
            starts = (before[:, site] <= radius) & initial
            ends = (after[:, site] <= radius) & live
            lone = starts.sum(1) == 1
            vacated = ~ends.any(1)
            stays = (starts & ends).any(1)
            alive = (starts & live).any(1)
            killed = (starts & lost[:, 5:] & (killer >= 0) & (killer < 5)).any(1)
            leaves = vacated & alive
            rotated = (starts & shift[:, 1 - site]).any(1)
            states = dict(
                stay=stays,
                leave=leaves,
                rotate=leaves & rotated,
                kill=vacated & ~alive & killed,
                replaced=~stays & ~vacated,
                other_death=vacated & ~alive & ~killed,
            )
            for scope, flag in dict(
                all=lone, no_early=lone & ~early, peace=lone & ~early & no_losses, close=lone & (length.min(1) <= 1000)
            ).items():
                for state, mask in states.items():
                    sel = flag & mask
                    if not sel.any():
                        continue
                    rec = dict(
                        site=name,
                        radius=radius,
                        scope=scope,
                        state=state,
                        n=sel.sum(),
                        rounds=len(f.loc[sel, cols].drop_duplicates()),
                        series=f.series[sel].nunique(),
                        carrier_dist=length[sel].min(1).mean(),
                        plant=plant[sel].mean(),
                        win=win[sel].mean(),
                        early=early[sel].mean(),
                    )
                    for split, forecast in pred.items():
                        for key, p in forecast.items():
                            rec[split + "_" + key] = p[sel].mean()
                            rec[split + "_" + key + "_excess"] = rec[key] - p[sel].mean()
                    rows.append(rec)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "splitanchor.csv", index=False)
    print("linked", len(use))
    print(table[(table.site == "near") & table.scope.isin(["all", "peace"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
