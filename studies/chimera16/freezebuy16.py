"""Anonymous loadouts at freeze end and two seconds later, development demos only."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from inventory16 import ITEMS, DemoParser, sources

FIELDS = ["health", "armor_value", "current_equip_value", "balance", "has_helmet", "has_defuser"]


def extract(job):
    path, key, rows = job
    starts = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][:, 0]
    demo = DemoParser(str(path))
    frame = demo.parse_ticks(["team_num", "inventory", *FIELDS], ticks=np.unique(np.r_[starts, starts + 128]).tolist())
    frame = frame[frame.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    result = np.full((len(rows), 2, 10, len(FIELDS) + len(ITEMS)), np.nan, "f")
    for k, ix in rows.groupby("round").indices.items():
        start = starts[k - 1]
        freeze = frame.loc[start]
        ids = [uid for team in (2, 3) for uid in sorted(freeze[(freeze.health > 0) & (freeze.team_num == team)].index)]
        assert len(set(ids)) == len(ids) == 10
        for m, t in enumerate((start, start + 128)):
            z = frame.loc[t].loc[ids]
            inv = np.array(
                [[a.count(item) for item in ITEMS] if isinstance(a, list) else [0] * len(ITEMS) for a in z.inventory]
            )
            result[ix, m] = np.c_[z[FIELDS].to_numpy(dtype=float), inv]
    return rows.index.to_numpy(), result


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    assert d.seconds.min() >= 2
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    jobs = [(path, name.replace("/", "_"), d.iloc[groups[name]]) for path, name in sources() if name in groups]
    out = np.full((len(d), 2, 10, len(FIELDS) + len(ITEMS)), np.nan, "f")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ix, v in pool.map(extract, jobs):
            out[ix] = v
    assert np.isfinite(out).all()
    test = d.seconds.to_numpy() == 10
    np.testing.assert_array_equal(out[test, 1, :, :4], h[test, 0, :, 5:9])
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    np.testing.assert_array_equal(out[test, 1, :, len(FIELDS) :] * (out[test, 1, :, 0:1] > 0), inv[test, 0])
    np.save(OUT / "freezebuy-local.npy", out)
    rows = []
    for key, slice_ in [("scored", test & (np.arange(len(d)) < n)), ("extra", test & (np.arange(len(d)) >= n))]:
        a, b = out[slice_].transpose(1, 0, 2, 3)
        rows.append(
            dict(
                group=key,
                rounds=len(a),
                slots=a.shape[0] * 10,
                changed_gear=(a[:, :, 2] != b[:, :, 2]).sum(),
                changed_cash=(a[:, :, 3] != b[:, :, 3]).sum(),
                changed_awp=(a[:, :, 12] != b[:, :, 12]).sum(),
                kits=b[:, :, 5].sum(),
                helmets=b[:, :, 4].sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "freezebuy.csv", index=False)


if __name__ == "__main__":
    main()
