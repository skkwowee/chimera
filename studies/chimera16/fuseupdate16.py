"""Sample repeated postplant clocks, with current equipment at every cut.
Use exact active ticks only. No interpolation from a later game state.
Each cutoff has an uninterrupted two-second history span since plant.
"""

import numpy as np
import pandas as pd
from fusekit16 import COLS, DemoParser, schedule, sources
from history16 import OUT, development, load_forecasts

AGES = np.array([3, 5, 10, 15, 20, 25, 30])
LAGS = np.array([128, 64, 32, 16, 0])


def extract(path, d, ix, key):
    r, start, plant = schedule(d, ix, key)
    stop = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][d["round"].to_numpy()[r] - 1, 1]
    i, j = np.where(plant[:, None] + AGES * 64 < stop[:, None])
    tick = plant[i] + AGES[j] * 64
    raw = DemoParser(str(path)).parse_ticks(
        ["team_num", *COLS], ticks=np.unique(np.r_[start, (tick[:, None] - LAGS).ravel()]).tolist()
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    ids = []
    for s in start:
        f = raw.loc[s]
        g = [sorted(f.index[(f.team_num == team) & (f.health > 0)]) for team in (2, 3)]
        assert [len(u) for u in g] == [5, 5]
        ids.append(g[0] + g[1])
    times = tick[:, None] - LAGS
    idx = pd.MultiIndex.from_arrays(
        [np.repeat(times.ravel(), 10), np.broadcast_to(np.array(ids)[i, None, :], (*times.shape, 10)).ravel()]
    )
    rec = raw.reindex(idx)
    data = rec[COLS].fillna(0).to_numpy("f").reshape(-1, len(LAGS), 10, len(COLS))
    return dict(
        r=r[i],
        tick=tick,
        age=AGES[j],
        clock=(tick - start[i]) / 64,
        x=data,
        missing=rec.health.isna().to_numpy().reshape(data.shape[:-1]),
    )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    archive = OUT / "fuseupdate_local"
    archive.mkdir(exist_ok=True)
    bank = []
    for path, name in sources():
        if name not in groups:
            continue
        key = name.replace("/", "_")
        file = archive / (key + ".npz")
        if not file.exists():
            val = extract(path, d, groups[name], key)
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **val)
            tmp.replace(file)
            print(len(bank) + 1, key, flush=True)
        with np.load(file) as z:
            bank.append(dict(z))
    assert len(groups) == len(bank)
    fields = {k: np.concatenate([b[k] for b in bank]) for k in bank[0]}
    r, age = fields["r"], fields["age"]
    loc = np.lexsort((age, r))
    data = {k: v[loc] for k, v in fields.items()}
    r, tick, x, age = [data[k] for k in ("r", "tick", "x", "age")]
    with np.load(OUT / "fuseclock-local.npz") as z:
        i = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(r, z["r"][i])
        np.testing.assert_array_equal(tick, z["tick"][i] + age * 64)
    live = x[:, -1, :, 5] > 0
    seen = live.any(1)
    active = live[:, :5].any(1) & live[:, 5:].any(1)
    assert (x[active, -1, :, 13].max(1) > 0).all()
    assert not (x[:, -1, :5, 15] > 0).any()
    rows = []
    for split, use in (("core", r < n), ("extra", r >= n)):
        for seconds in AGES:
            at = use & (age == seconds)
            m = at & active
            rows.append(
                dict(
                    split=split,
                    age=seconds,
                    running=at.sum(),
                    absent=(at & ~seen).sum(),
                    both=m.sum(),
                    past_gap=(data["missing"][m] & live[m, None]).sum(),
                    players=live[m].sum(),
                    ctwins=(1 - d.win.to_numpy()[r[m]]).sum(),
                    defusing=((x[m, -1, :, 12] > 0) & live[m]).sum(),
                    kits=((x[m, -1, :, 15] > 0) & live[m]).sum(),
                )
            )
    np.savez_compressed(OUT / "fuseupdate-local.npz", lags=LAGS, **{k: v[active] for k, v in data.items()})
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "fuseupdate.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
