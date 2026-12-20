"""Retrospective incoming firearm-hit timing on hidden pacedanger16 player rows.

First opposing firearm HP damage to each player in +1..128 ticks or none
before the horizon / round end. Hidden means no sampled enemy sight of
the player at cutoff. Exposure at +64 ticks is observed only for linked
survivors; this can precede or follow damage. Round means count player
observations, repeating some windows and rounds. Predictions are frozen
before these future groups are constructed. No causal or calibration claim.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from paceall16 import outcomes
from pacedanger16 import targets


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"][:n] > 0)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    ok, _ = outcomes(d, h, r, j)
    labels = targets(d, h, r, j, ok)
    hidden, gun = labels["hidden"]
    linked, exposure = labels["sight"]
    assert hidden.sum() == 48153
    np.testing.assert_array_equal(linked, hidden & ok)
    np.testing.assert_array_equal(dev.win.to_numpy(), d.win.to_numpy()[:n])
    hits = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, j, 0]
    delay = np.where(hits > 0, hits, 321).min(1)
    np.testing.assert_array_equal(delay <= 64, gun[:, 0])
    bands = {
        "early": delay <= 31,
        "late": (delay >= 32) & (delay <= 128),
        "none": delay > 128,
    }
    assert (np.stack(list(bands.values())).sum(0) == 1).all()
    # Split late hits around the endpoint to distinguish exposure before damage.
    bands.update(
        all=delay > 0,
        late_through_64=(delay >= 32) & (delay <= 64),
        late_after_64=(delay >= 65) & (delay <= 128),
    )
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    side = j < 5
    win = dev.win.to_numpy()[r] == side
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r]
        own = np.where(side, p, 1 - p)
        for name, group in [("both", hidden), ("T", hidden & side), ("CT", hidden & ~side)]:
            for band, mask in bands.items():
                take = group & mask
                seen = take & linked
                rows.append(
                    dict(
                        split=split,
                        side=name,
                        timing=band,
                        eligible=group.sum(),
                        players=take.sum(),
                        windows=np.unique(r[take]).size,
                        rounds=np.unique(rd[take]).size,
                        rate=take.sum() / group.sum(),
                        linked_survivors=seen.sum(),
                        exposed_1s=exposure[seen, 0].sum(),
                        exposure_rate=exposure[seen, 0].mean() if seen.any() else np.nan,
                        own_wins=win[take].sum(),
                        own_win_rate=win[take].mean(),
                        incumbent=own[take].mean(),
                        own_minus_incumbent=(win[take] - own[take]).mean(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "delaybaseline.csv", index=False)
    print(out.query("side == 'both'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
