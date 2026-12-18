"""Team-window first events under two single-target sightlines. No fitted model."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    sight = np.load(OUT / "pastview-local.npz")["possible"][:n, -1] & valid
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :, :, 0]
    when = np.load(OUT / "outcomes-local.npz")["when"][:n]
    fire = np.where(valid & (gun > 0) & (gun <= 64), gun, 999)
    loss = np.where((when > 0) & (when <= 64), when, 999)
    events = []
    for team in (0, 1):
        own = side == team
        lines = sight[:, own, :]
        r = np.flatnonzero((lines.sum((1, 2)) == 2) & (lines.any(2).sum(1) == 2))
        targets = lines[r].any(1)
        same = targets.sum(1) == 1
        first_own = fire[r][:, own, :].min((1, 2))
        first_other = fire[r][:, ~own, :].min((1, 2))
        friendly = loss[r][:, own].min(1)
        enemy = loss[r][:, ~own].min(1)
        used = np.where(lines[r], fire[r][:, own, :], 999).min((1, 2))
        target_loss = np.where(targets, loss[r], 999).min(1)
        sizes = live[r].reshape(-1, 2, 5).sum(2)
        events.append(
            pd.DataFrame(
                dict(
                    row=r,
                    series=dev.series.to_numpy()[r],
                    same=same,
                    eligible=sizes[:, 1 - team] >= 2,
                    even=sizes[:, 0] == sizes[:, 1],
                    hit_first=first_own < first_other,
                    hit_against=first_own > first_other,
                    hit_tie=(first_own == first_other) & (first_own <= 64),
                    hit_none=(first_own == 999) & (first_other == 999),
                    by_link=(used == first_own) & (first_own < first_other),
                    enemy_first=enemy < friendly,
                    own_first=friendly < enemy,
                    death_tie=(enemy == friendly) & (enemy <= 64),
                    death_none=(enemy == 999) & (friendly == 999),
                    target_first=(target_loss == enemy) & (enemy < friendly),
                )
            )
        )
    t = pd.concat(events, ignore_index=True)
    rows = []
    for subset, mask in (("all", t.row >= 0), ("choice", t.eligible), ("even", t.even)):
        for same, g in t[mask].groupby("same"):
            counts = g.loc[:, "hit_first":].sum().to_dict()
            rows.append(
                dict(
                    subset=subset,
                    target="shared" if same else "distinct",
                    team_windows=len(g),
                    windows=g.row.nunique(),
                    series=g.series.nunique(),
                    **counts,
                    hit_rate=g.hit_first.mean(),
                    enemy_first_rate=g.enemy_first.mean(),
                )
            )
    table = pd.DataFrame(rows)
    assert (table.team_windows == table.hit_first + table.hit_against + table.hit_tie + table.hit_none).all()
    assert (table.team_windows == table.enemy_first + table.own_first + table.death_tie + table.death_none).all()
    print(table.round(4).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "sharedbins.csv", index=False)


if __name__ == "__main__":
    main()
