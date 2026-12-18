"""Align C4 and grenade pickup ticks to same-source sounds and prior combat."""

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources

UTILITY = {"smokegrenade", "flashbang", "hegrenade", "incgrenade", "molotov", "decoy"}


def extract(path, key, d, h):
    times = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    starts = times[:, 0]
    now = starts[d["round"].to_numpy() - 1] + 64 * d.seconds.to_numpy(int)
    demo = DemoParser(str(path))
    data = dict(
        demo.parse_events(
            ["item_pickup", "player_sound", "player_death", "bomb_dropped"],
            player=["X", "Y", "Z", "velocity_X", "velocity_Y"],
        )
    )
    ev = data["item_pickup"].copy()
    keys = ["tick", "user_steamid"]
    ev["bundle"] = ev.duplicated(keys, keep=False)
    ev = ev[ev.item.isin(UTILITY | {"c4"})].copy()
    ev["bomb"] = ev.item == "c4"
    ev = ev.sort_values(["tick", "bomb"]).drop_duplicates(keys, keep="last")
    ev["radius"] = 0.0
    if "player_sound" in data:
        sound = data["player_sound"]
        sound = sound[(~sound.step) & (sound.radius > 0)]
        lookup = sound.groupby(keys).radius.max()
        ev["radius"] = lookup.reindex(pd.MultiIndex.from_frame(ev[keys]), fill_value=0).to_numpy()
    raw = demo.parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[starts, now]).tolist())
    roster = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    rows = []
    for k, ix in d.groupby("round").indices.items():
        start = starts[k - 1]
        first = roster.loc[start]
        ids = [i for team in (2, 3) for i in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        hp = roster.health.reindex(pd.MultiIndex.from_product([now[ix], ids])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(hp, h[ix, -1, :, 5])
        sub = ev[(ev.tick > start + 640) & (ev.tick <= now[ix].max())]
        deaths = data["player_death"]
        drops = data.get("bomb_dropped")
        for e in sub.itertuples():
            index = ix[(now[ix] > e.tick) & (now[ix] - e.tick <= 256)]
            if not len(index):
                continue
            j = ids.index(int(e.user_steamid))
            recent = deaths[(deaths.tick >= e.tick - 192) & (deaths.tick < e.tick)]
            killed = recent.attacker_steamid.astype(str).eq(str(e.user_steamid)).any()
            dropdeath = False
            if e.bomb and drops is not None:
                prev = drops[(drops.tick >= start) & (drops.tick < e.tick)]
                if len(prev):
                    last = prev.tick.max()
                    dropdeath = (
                        (deaths.tick == last) & deaths.user_steamid.isin(prev[prev.tick == last].user_steamid)
                    ).any()
            for a in index:
                rows.append(
                    dict(
                        row=d.index[a],
                        slot=j,
                        lag=now[a] - e.tick,
                        bomb=e.bomb,
                        bundle=e.bundle,
                        silent=e.silent,
                        radius=e.radius,
                        x=e.user_X,
                        y=e.user_Y,
                        z=e.user_Z,
                        speed=np.hypot(e.user_velocity_X, e.user_velocity_Y),
                        death=len(recent) > 0,
                        killed=killed,
                        dropdeath=dropdeath,
                    )
                )
    return pd.DataFrame(rows)


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    folder = OUT / "pickcue_local"
    folder.mkdir(exist_ok=True)
    done = np.zeros(len(d), bool)
    blocks = []
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".pkl")
        if not file.exists():
            extract(path, key, d.iloc[ix], h[ix]).to_pickle(file)
        block = pd.read_pickle(file)
        if len(block):
            assert block.row.isin(ix).all()
            blocks.append(block)
        assert not done[ix].any()
        done[ix] = True
        print(done.sum(), flush=True)
    assert done.all()
    z = pd.concat(blocks, ignore_index=True)
    assert z.lag.between(1, 256).all() and not z.duplicated(["row", "slot", "lag"]).any()
    assert (z.loc[z.bomb, "slot"] < 5).all()
    z.to_pickle(OUT / "pickcue-local.pkl")
    print(z.groupby(["bomb", "silent"]).radius.agg(["size", "median", "max"]))


if __name__ == "__main__":
    main()
