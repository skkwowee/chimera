"""Unique preplant flashes in live five-on-five rounds, development only.

The observed detonation tick is time zero. Keep players in freeze order
(T then CT, sorted IDs per side). Discard ambiguous simultaneous blasts,
unknown throwers and unavailable onset frames. Require one second since
freeze. Future poses are separate labels and are masked beyond round end.
"""

import sys

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import DEST, OUT, development, load_forecasts

OFF = np.array([-64, -32, -16, -1, 0, 16, 32, 64, 128])


def parse(path, key, rows):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    plant = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
    demo = DemoParser(str(path))
    ev = demo.parse_event("flashbang_detonate")
    times = ev.tick.to_numpy(int)
    state = demo.parse_ticks(
        ["team_num", *FIELDS], ticks=np.unique(np.r_[bounds[:, 0], (times[:, None] + OFF).ravel()]).tolist()
    )
    state = state[state.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert state.index.is_unique
    counts = np.zeros(6, int)
    records = []
    for k, rounds in rows.groupby("round"):
        start, end = bounds[k - 1]
        stop = start + plant[k - 1] if np.isfinite(plant[k - 1]) else end
        first = state.loc[start]
        sides = [sorted(first.index[(first.team_num == v) & (first.health > 0)]) for v in (2, 3)]
        assert list(map(len, sides)) == [5, 5]
        ids = sides[0] + sides[1]
        seq = ev[(times >= start + 64) & (times < min(stop, end))]
        counts[0] += len(seq)
        seq = seq[~seq.tick.duplicated(keep=False)]
        counts[1] += len(seq)
        for row in seq.itertuples():
            if pd.isna(row.user_steamid) or int(row.user_steamid) not in ids:
                continue
            counts[2] += 1
            t = int(row.tick)
            block = state.reindex(pd.MultiIndex.from_product([t + OFF, ids]))
            x = block[FIELDS].fillna(0).to_numpy("f").reshape(len(OFF), 10, -1)
            ok = block.health.notna().to_numpy().reshape(len(OFF), 10) & ((t + OFF[:, None]) <= end)
            x[~ok] = 0
            if not ok[4].all():
                continue
            counts[3] += 1
            if not (x[4, :, 5] > 0).all():
                continue
            counts[4] += 1
            if not ok[3].all():
                continue
            assert (x[3, :, 5] > 0).all()
            counts[5] += 1
            records.append(
                (
                    rounds.index.min(),
                    t,
                    (t - start) / 64,
                    ids.index(int(row.user_steamid)),
                    [row.x, row.y, row.z],
                    x,
                    ok,
                )
            )
    assert records, key
    return dict(
        zip(
            ("r", "tick", "clock", "who", "xyz", "x", "present"),
            map(np.asarray, zip(*records, strict=True)),
            strict=True,
        )
    ), counts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    folder = OUT / "popgrid_local"
    folder.mkdir(exist_ok=True)
    bank = []
    for path, name in sources():
        if name not in groups:
            continue
        if len(sys.argv) > 1 and sorted(groups).index(name) % 2 != int(sys.argv[1]):
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".npz")
        if not file.exists():
            data, cnt = parse(path, key, d.iloc[groups[name]])
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data, counts=cnt)
            tmp.replace(file)
            print(len(bank) + 1, key, cnt, flush=True)
        with np.load(file) as z:
            bank.append(dict(z))
    if len(sys.argv) > 1:
        return
    assert len(bank) == len(groups)
    fields = {k: np.concatenate([a[k] for a in bank]) for k in bank[0] if k != "counts"}
    order = np.lexsort((fields["tick"], fields["r"]))
    out = {k: v[order] for k, v in fields.items()}
    r, tick, who, x = [out[k] for k in ("r", "tick", "who", "x")]
    assert len(np.unique(np.c_[r, tick], axis=0)) == len(r)
    assert not (x[:, 4, :, 13] > 0).any()
    assert np.isfinite(out["xyz"]).all()
    fresh = (x[:, 3, :, 14] == 0) & (x[:, 4, :, 14] > 0)
    enemy = who[:, None] // 5 != np.arange(10) // 5
    rows = []
    for split, m in (("core", r < n), ("extra", r >= n)):
        totals = np.sum([b["counts"] for b in bank if m[np.searchsorted(r, b["r"][0])]], axis=0)
        assert totals[-1] == m.sum()
        rows.append(
            dict(
                split=split,
                scheduled=totals[0],
                unambiguous=totals[1],
                assigned=totals[2],
                present=totals[3],
                ten=totals[4],
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                t_throw=(who[m] < 5).sum(),
                enemy=(enemy & fresh)[m].any(1).sum(),
                ally=(~enemy & fresh)[m].any(1).sum(),
                missing_past=(~out["present"][m, :5]).sum(),
                missing_future=(~out["present"][m, 5:]).sum(),
            )
        )
    np.savez_compressed(OUT / "popgrid-local.npz", offsets=OFF, **out)
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "popgrid.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
