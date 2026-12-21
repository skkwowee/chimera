"""Audit the end of the current round and equipment at the next round_start.
Outcome data only. Restrict carryover analysis to same roster and CT side.
Exclude the final round and any break with multiple starts. Equipment at
the start event is a proxy. No item history or purchase intent is inferred.
"""

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from history16 import OUT, development, load_forecasts


def read(path, part, name, plants):
    pairs = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
    demo = DemoParser(str(path))
    ev = dict(demo.parse_events(["round_start", "player_death"]))
    starts = ev["round_start"].tick.to_numpy(int)
    records = []
    for k, group in part.groupby("round"):
        r = group.index.min()
        if r not in plants or k >= len(pairs):
            continue
        s, e = pairs[k - 1]
        freeze = pairs[k, 0]
        nxt = starts[(starts > e) & (starts < freeze)]
        if len(nxt) != 1:
            continue
        records.append((r, s, e, nxt[0], freeze))
    rows = []
    if records:
        raw = demo.parse_ticks(
            ["team_num", "health", "current_equip_value"], ticks=np.unique(np.array(records)[:, 1:]).tolist()
        )
        table = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        death = ev["player_death"]
        for r, s, e, nxt, freeze in records:
            a = table.loc[s]
            ids = sorted(a.index[(a.team_num == 3) & (a.health > 0)])
            assert len(ids) == 5
            after = table.loc[freeze]
            if sorted(after.index[(after.team_num == 3) & (after.health > 0)]) != ids:
                continue
            end = table.reindex(pd.MultiIndex.from_product([[e], ids]))
            opening = table.reindex(pd.MultiIndex.from_product([[nxt], ids]))
            if not ((opening.team_num == 3) & (opening.health > 0)).all():
                continue
            extra = death[(death.tick > e) & (death.tick < nxt)]
            lost = pd.Index(list(map(str, ids))).isin(extra.user_steamid.astype(str))
            for j in range(5):
                rows.append(
                    [
                        r,
                        j + 5,
                        nxt - e,
                        int(end.health.iloc[j] > 0),
                        int(lost[j]),
                        opening.current_equip_value.iloc[j],
                        after.loc[ids[j], "current_equip_value"],
                    ]
                )
    return np.array(rows, dtype=float).reshape(-1, 7)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    plants = set(np.load(OUT / "fuseclock-local.npz")["r"])
    folder = OUT / "fusecarry_local"
    folder.mkdir(exist_ok=True)
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    out = []
    for path, name in sources():
        if name not in groups:
            continue
        key = name.replace("/", "_")
        cache = folder / (key + ".npy")
        if not cache.exists():
            data = read(path, d.iloc[groups[name]], key, plants)
            tmp = cache.with_suffix(".tmp.npy")
            np.save(tmp, data)
            tmp.replace(cache)
            print(len(out) + 1, key, len(data), flush=True)
        out.append(np.load(cache))
    assert len(out) == len(groups)
    data = np.vstack(out)
    assert np.isfinite(data).all()
    np.save(OUT / "fusecarry-local.npy", data)
    rows = []
    r, ct, gap, live, late, gear, buy = data.T
    assert np.unique(data[:, :2], axis=0).shape[0] == len(data)
    for split, use in (("core", r < n), ("extra", r >= n)):
        for kind, m in dict(dead=live == 0, late=(live == 1) & (late == 1), survived=(live == 1) & (late == 0)).items():
            sel = use & m
            rows.append(
                dict(
                    split=split,
                    scope=kind,
                    n=sel.sum(),
                    rounds=len(np.unique(r[sel])),
                    opening_mean=gear[sel].mean(),
                    opening_median=np.median(gear[sel]),
                    over_2000=(gear[sel] > 2000).sum(),
                    freeze_mean=buy[sel].mean(),
                )
            )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "fusecarry.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
