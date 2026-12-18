"""Recent versus older opposing damage, matched on remaining HP and sight.

For each recent player-window, average all eligible older controls in
different series. Controls may recur. Death ties count separately.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(d.win[:n], dev.win)
    x = h[:n, -1]
    live = x[..., 5] > 0
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n].any(2)
    r, i = np.where(live & hit.any(1))
    age = hit[r, ::-1, i].argmax(1)
    hp = x[r, i, 5]
    assert (hp < 100).all()
    v = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    side = np.arange(10) // 5
    v &= (side[:, None] != side) & live[:, :, None] & live[:, None, :]
    incoming = v.any(1)[r, i]
    outgoing = v.any(2)[r, i]
    exposure = incoming.astype(int) * 2 + outgoing
    when = np.load(OUT / "outcomes-local.npz")["when"][:n]
    t = np.where(when > 0, when, 999)
    first = t.min(1)
    resolved = (first < 999) & ((t == first[:, None]).sum(1) == 1)
    victim = t.argmin(1)
    player = (victim[r] == i) & resolved[r]
    team = (victim[r] // 5 == i // 5) & resolved[r]
    series = pd.factorize(dev.series)[0][r]
    phase = x[r, 0, 13] > 0
    count = live.reshape(n, 2, 5).sum(2)[r]
    maps = pd.factorize(dev["map"])[0][r]
    older = np.flatnonzero(age >= 4)
    rows = []
    for label, select in [
        ("last_second", age < 2),
        ("last_half", age == 0),
        ("preceding_half", age == 1),
        ("one_to_two", (age >= 2) & (age < 4)),
    ]:
        recent = np.flatnonzero(select)
        a = recent[:, None]
        b = older[None, :]
        gap = abs(hp[a] - hp[b])
        base = (
            (series[a] != series[b])
            & (i[a] // 5 == i[b] // 5)
            & (phase[a] == phase[b])
            & (gap <= 5)
            & (exposure[a] == exposure[b])
        )
        same_count = (count[a] == count[b]).all(-1)
        for name, match in [
            ("base", base),
            ("exact_hp", base & (gap == 0)),
            ("counts", base & same_count),
            ("counts_map", base & same_count & (maps[a] == maps[b])),
        ]:
            z = match.any(1)
            j = recent[z]
            eligible = match[z]
            weights = eligible / eligible.sum(1, keepdims=True)
            outcomes = np.column_stack([hp, player, team, when[r, i] > 0, ~resolved[r]])
            ref = weights @ outcomes[older]
            for group, mask in [
                ("all", j >= 0),
                ("hidden", exposure[j] == 0),
                ("incoming", incoming[j]),
                ("mutual", exposure[j] == 3),
            ]:
                if not mask.any():
                    continue
                idx = j[mask]
                diff = player[idx] - ref[mask, 1]
                by = pd.Series(diff).groupby(series[idx]).mean()
                row = dict(
                    age=label,
                    match=name,
                    group=group,
                    players=len(idx),
                    windows=np.unique(r[idx]).size,
                    controls=eligible[mask].any(0).sum(),
                    series=len(by),
                    positive=(by > 0).sum(),
                    first_count=player[idx].sum(),
                    gap=diff.mean(),
                    window_gap=pd.Series(diff).groupby(r[idx]).mean().mean(),
                )
                for k, key in enumerate(["hp", "first", "side_first", "dead", "unresolved"]):
                    row[key] = outcomes[idx, k].mean()
                    row["older_" + key] = ref[mask, k].mean()
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "injurybins.csv", index=False)
    print(result[(result.age == "last_second") & (result.group == "all")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
