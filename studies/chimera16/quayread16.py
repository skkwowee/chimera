"""Read C4 selection, zone flags and inputs every eight ticks.

Development only. Freeze player order by team and ID at freeze end.
The private cache has a past history through the forecast and future
labels, stored separately. No raw identities are saved. Round ends and
postplant times censor candidate attempts, never prediction inputs.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from inventory16 import DemoParser, sources
from passagegrid16 import read
from zones16 import ZONE

TIMES = np.arange(-128, 641, 8)
PAST = TIMES <= 0


def path(tag):
    return OUT / f"quayread-c4-{tag}-local.npz"


def get(file, frame, start, health):
    ticks = start[:, None] + 64 * frame.seconds.to_numpy(int)[:, None] + TIMES
    times = np.unique(np.r_[start, ticks.ravel()])
    parser = DemoParser(str(file))
    fields = ["team_num", "health", "active_weapon_name", "FIRE", "USE", ZONE, "buttons"]
    df = parser.parse_ticks(fields, ticks=times.tolist())
    f = df[df.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    flags = np.zeros((*ticks.shape, 10, 5), np.uint8)
    for _k, ids in frame.groupby("round").indices.items():
        s = f.loc[start[ids[0]]]
        players = [sorted(s.index[(s.team_num == side) & (s.health > 0)]) for side in (2, 3)]
        assert list(map(len, players)) == [5, 5]
        unique, back = np.unique(ticks[ids], return_inverse=True)
        sub = f.reindex(pd.MultiIndex.from_product([unique, players[0] + players[1]]))
        hp = sub.health.fillna(0).to_numpy()
        live = hp > 0
        name = sub.active_weapon_name.fillna("").str.lower()
        buttons = sub.buttons.fillna(0).to_numpy(np.int64)
        x = np.c_[name.eq("c4 explosive"), sub[ZONE].eq(True), sub["FIRE"].eq(True), sub["USE"].eq(True), hp]
        values = np.asarray(x, dtype=np.uint8) * live[:, None]
        assert np.array_equal(values[live, 2], buttons[live] & 1)
        assert np.array_equal(values[live, 3], (buttons[live] & 32) > 0)
        flags[ids] = values.reshape(-1, 10, 5)[back.reshape(len(ids), -1)]
    np.testing.assert_array_equal(flags[:, 16, :, 4], health)
    return flags


def main(part):
    d, h = development()[:2]
    p = read()
    r = p["r"]
    key = d.series.astype(str) + "/" + d.demo
    groups = key.iloc[r].reset_index(drop=True).groupby(key.iloc[r].to_numpy()).indices
    assert len(groups) == 83
    files = {name: file for file, name in sources() if name in groups}
    a = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    z = np.load(OUT / "zones-local.npy", mmap_mode="r")
    for k, (name, ix) in enumerate(groups.items()):
        if k % 4 != part:
            continue
        j = r[ix]
        if not path(k).exists():
            with np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz")) as f:
                start = f["rounds"][d["round"].to_numpy()[j] - 1, 0]
            t = get(files[name], d.iloc[j], start, h[j, -1, :, 5])
            np.savez_compressed(path(k), r=j, past=t[:, PAST], future=t[:, ~PAST])
        with np.load(path(k)) as f:
            np.testing.assert_array_equal(f["r"], j)
            v = f["past"]
        np.testing.assert_array_equal(v[:, ::4, :, 4], h[j, -5:, :, 5])
        np.testing.assert_array_equal(v[:, ::4, :, 0], a[j, :, :, 0] == 3)
        np.testing.assert_array_equal(v[:, ::4, :, 1], z[j, -5:])
        print(k, len(ix), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, choices=range(4), required=True)
    main(p.parse_args().part)
