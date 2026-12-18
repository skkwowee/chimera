"""Compare 3s sole-defender deaths with and without a linked +5s snapshot.

Replacement is observed only where the +3s roster and positions are
available. Unlinked deaths retain their exact event ordering even when
the round ends. All results are descriptive counts on scored development.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    h = np.load(base / "history.npy", mmap_mode="r")
    path = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(path["source"][: len(d)] > 0)
    frame = d.iloc[ix]
    remaining = pd.read_csv(base / "endpoint/labels.csv", nrows=len(d)).remaining.to_numpy()[ix]
    live = h[ix, -1, :, 5] > 0
    r = np.arange(len(ix))
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    dist = path["dist"][ix, :, -1, :, 0]
    order = dist[r, :, c].argsort(1)
    route = dist[r[:, None], order, 5:]
    data = np.load(OUT / "splitall-local.npz")
    sel = data["use"] < len(d)
    pos = np.searchsorted(ix, data["use"][sel])
    np.testing.assert_array_equal(ix[pos], data["use"][sel])
    np.testing.assert_allclose(route[pos], data["before"][sel], atol=0.001)
    linked = np.zeros(len(ix), bool)
    linked[pos] = True
    outcome = np.load(OUT / "outcomes-local.npz")
    raw = outcome["when"][ix]
    who = outcome["who"][ix]
    ticks = np.where(raw > 0, raw, 999)
    assert ((ticks == 999) | (ticks <= remaining[:, None])).all()
    alive = live & (ticks > 192)
    np.testing.assert_array_equal(alive[pos, 5:], data["live"][sel])
    first = ticks.min(1)
    unique = (ticks == first[:, None]).sum(1) == 1
    credited = (who[:, 5:] >= 0) & (who[:, 5:] < 5)
    ct = np.where(credited, ticks[:, 5:], 999)
    first_ct = ct.min(1)
    single_ct = (ct == first_ct[:, None]).sum(1) == 1
    no_ct = ~alive[:, 5:].any(1)
    base_win = np.load(OUT / "forkmix-maps-local.npz")["both"][ix]
    win = frame.win.to_numpy()
    rows = []
    for radius in [500, 750, 1000]:
        for k, site in enumerate(["near", "far"]):
            initial = live[:, 5:] & (route[:, k] <= radius)
            lone = initial.sum(1) == 1
            v = initial.argmax(1) + 5
            death = ticks[r, v]
            dead = death <= 192
            killer = who[r, v]
            valid = dead & (killer >= 0) & (killer < 5)
            first_pair = valid & (death == first) & unique & live[r, killer.clip(min=0)]
            earliest_ct = valid & (death == first_ct) & single_ct
            later_ct = valid & (death > first_ct)
            tied_ct = valid & (death == first_ct) & ~single_ct
            np.testing.assert_array_equal(earliest_ct | later_ct | tied_ct, valid)
            delta = ticks[r, killer] - death
            reply = who[r, killer]
            traded = valid & (delta > 0) & (delta <= 128) & (reply >= 5) & (reply != v)
            empty = np.zeros(len(ix), bool)
            empty[pos] = ~((data["after"][sel, k] <= radius) & data["live"][sel]).any(1)
            groups = dict(
                all=lone,
                linked=lone & linked,
                unlinked=lone & ~linked,
                ended_by_3=lone & ~linked & (remaining <= 192),
                missing_after_3=lone & ~linked & (remaining > 192),
                linked_dead_empty=lone & linked & dead & empty,
                linked_dead_replaced=lone & linked & dead & ~empty,
            )
            for scope, selrow in groups.items():
                lost = selrow & dead
                kill = selrow & valid
                rows.append(
                    dict(
                        site=site,
                        radius=radius,
                        scope=scope,
                        windows=selrow.sum(),
                        deaths=lost.sum(),
                        death_rate=lost.sum() / selrow.sum() if selrow.any() else np.nan,
                        credited=kill.sum(),
                        uncredited=(lost & ~valid).sum(),
                        first_pair=(selrow & first_pair).sum(),
                        prior_death=(kill & (death > first)).sum(),
                        tied_first=(kill & (death == first) & ~unique).sum(),
                        first_credited_ct=(selrow & earliest_ct).sum(),
                        later_credited_ct=(selrow & later_ct).sum(),
                        tied_credited_ct=(selrow & tied_ct).sum(),
                        traded=(selrow & traded).sum(),
                        no_ct_left=(kill & no_ct).sum(),
                        round_ended=(kill & (remaining <= 192)).sum(),
                        rounds=len(frame.loc[kill, ["series", "demo", "round"]].drop_duplicates()),
                        t_wins=win[kill].sum(),
                        predicted=base_win[kill].mean() if kill.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "splitcensor.csv", index=False)
    print(out[out.radius == 750].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
