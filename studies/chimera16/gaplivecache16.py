"""Sample all ten slots through each strict opening death on development only.

The clock is the tick of the observed death. A second archive time one
tick earlier permits strict timing checks. The previous four seconds
supply history at 8 Hz. No later roster or event enters these fields.
Raw caches stay local. Missing frames are stored as zero, with health
alignment checked on both sides of the first death. Last column is a
positive clip and no reload flag, not a promise the item can fire.
"""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from gapreplytiming16 import timeline
from history16 import OUT, development

LAGS = np.r_[np.arange(256, 0, -8), 1, 0]
FIELDS = [
    "X",
    "Y",
    "Z",
    "yaw",
    "pitch",
    "health",
    "armor_value",
    "current_equip_value",
    "active_weapon_ammo",
    "is_in_reload",
    "is_scoped",
    "duck_amount",
    "is_defusing",
    "is_bomb_planted",
    "flash_duration",
]


def extract(path, key, d, clock, h):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start, end = bounds[d["round"].to_numpy() - 1].T
    cutoff = start + 64 * d.seconds.to_numpy(int)
    tick = cutoff + clock
    ticks = tick[:, None] - LAGS
    assert (ticks >= start[:, None]).all() and (tick <= end).all()
    parser = DemoParser(str(path))
    roster = parser.parse_ticks(
        ["team_num", *FIELDS],
        ticks=np.unique(np.r_[bounds[:, 0], cutoff, ticks.ravel()]).tolist(),
    )
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    states = np.zeros((len(d), len(LAGS), 10, len(FIELDS) + 1), dtype="f")
    events = dict(parser.parse_events(["weapon_fire", "player_sound"], player=["X", "Y", "Z"]))
    fire = events["weapon_fire"]
    fire = fire[fire.weapon.str.removeprefix("weapon_").isin(GUNS)]
    step = events.get("player_sound", pd.DataFrame(columns=["step", "tick", "user_steamid"]))
    step = step[step.step == 1].sort_values("tick", kind="stable")
    shots = np.zeros((len(d), 8, 10), dtype="i2")
    sounds = np.zeros((len(d), 8, 10, 6), dtype="f")
    for k, ix in d.groupby("round").indices.items():
        s, e = bounds[k - 1]
        first = roster.loc[s]
        ids = [i for team in (2, 3) for i in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        old = roster.health.reindex(pd.MultiIndex.from_product([cutoff[ix], ids])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(old, h[ix, -1, :, 5])
        state = roster.reindex(pd.MultiIndex.from_product([ticks[ix].ravel(), ids]))
        state = state[FIELDS].copy()
        state["loaded"] = (state.active_weapon_ammo > 0) & (state.is_in_reload == 0)
        states[ix] = state.fillna(0).to_numpy(dtype="f").reshape(len(ix), len(LAGS), 10, -1)
        for v, table in enumerate((fire, step)):
            q = table[(table.tick >= s) & (table.tick <= e)]
            lag = tick[ix, None] - q.tick.to_numpy(int)[None, :]
            row, col = np.where((lag >= 0) & (lag < 64))
            if not len(row):
                continue
            delay = lag[row, col]
            slot = pd.Index(list(map(str, ids))).get_indexer(q.user_steamid.astype(str))[col]
            assert (slot >= 0).all()
            loc = (ix[row], 7 - delay // 8, slot)
            if v == 0:
                np.add.at(shots, loc, 1)
            else:
                np.add.at(sounds[..., 0], loc, 1)
                flat = np.ravel_multi_index(loc, shots.shape)
                _, last = np.unique(flat[::-1], return_index=True)
                last = len(flat) - 1 - last
                xyz = q[["radius", "user_X", "user_Y", "user_Z"]].to_numpy()[col[last]]
                sounds.reshape(-1, 6)[flat[last], 1:] = np.c_[delay[last], xyz]
    assert np.isfinite(states).all() and np.isfinite(sounds).all()
    return dict(x=states, fire=shots, steps=sounds, tick=tick)


def main():
    d, h, _, _ = development()
    t = timeline(h)
    r = np.flatnonzero(t["first_tick"] > 0)
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    directory = OUT / "gaplive_local"
    directory.mkdir(exist_ok=True)
    cache = {}
    complete = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in complete
        key = name.replace("/", "_")
        file = directory / (key + ".npz")
        sub = r[ix]
        if not file.exists():
            z = extract(path, key, d.iloc[sub], t["first_tick"][sub], h[sub])
            temp = file.with_suffix(".pending.npz")
            np.savez_compressed(temp, r=sub, **z)
            temp.replace(file)
        with np.load(file) as z:
            np.testing.assert_array_equal(z["r"], sub)
            for k in ("x", "fire", "steps", "tick"):
                v = z[k]
                if k not in cache:
                    cache[k] = np.zeros((len(r), *v.shape[1:]), dtype=v.dtype)
                cache[k][ix] = v
        # Reconstruct from numeric fields to keep local archives compatible.
        x = cache["x"][ix]
        cache["x"][ix, :, :, 15] = (x[..., 8] > 0) & (x[..., 9] == 0)
        complete.add(name)
        print(len(complete), len(set(names)), len(ix), flush=True)
    assert complete == set(names)
    before = h[r, -1, :, 5] > 0
    after = before.copy()
    after[np.arange(len(r)), t["victim"][r]] = False
    x = cache["x"]
    for lag, ref in [(-2, before), (-1, after)]:
        delta = (x[:, lag, :, 5] > 0) != ref
        print("roster mismatches", lag, delta.any(1).sum(), delta.sum())
        assert not delta.any()
    assert len(r) == 5317 and len(complete) == 83
    assert (x[..., 15] == ((x[..., 8] > 0) & (x[..., 9] == 0))).all()
    assert not (cache["steps"][..., 1] > 63).any()
    np.savez_compressed(OUT / "gaplivecache-local.npz", r=r, lags=LAGS, **cache)


if __name__ == "__main__":
    main()
