"""Rejoin current firearm injury severity and weapon class in development only."""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, OUT, DemoParser, sources
from history16 import development


def main():
    d = development()[0]
    z = dict(np.load(OUT / "alltrain-local.npz"))
    rows = d.iloc[z["r"]].reset_index(drop=True)
    names = rows.series.astype(str) + "/" + rows.demo
    paths = {name: path for path, name in sources() if name in set(names)}
    assert len(paths) == 83
    data = np.full((len(rows), 6), -1, int)
    folder = OUT / "allseverity_local"
    folder.mkdir(exist_ok=True)
    for number, (name, ix) in enumerate(rows.groupby(names).indices.items()):
        key = name.replace("/", "_")
        dest = folder / (key + ".npz")
        if not dest.exists():
            bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
            demo = DemoParser(str(paths[name]))
            roster = demo.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
            hurt = demo.parse_event("player_hurt")
            hurt = hurt[hurt.dmg_health > 0].copy()
            hurt = hurt[~hurt.duplicated(["tick", "user_steamid"], keep=False)]
            for rnd, idx in rows.iloc[ix].groupby("round").indices.items():
                start, end = bounds[rnd - 1]
                at = roster[(roster.tick == start) & (roster.health > 0) & roster.team_num.isin([2, 3])]
                ids = pd.Index(at.sort_values(["team_num", "steamid"]).steamid.astype(str))
                assert len(ids) == 10
                g = hurt[(hurt.tick > start) & (hurt.tick <= end)]
                index = pd.MultiIndex.from_arrays(
                    [
                        g.tick.to_numpy() - start,
                        ids.get_indexer(g.attacker_steamid.astype(str)),
                        ids.get_indexer(g.user_steamid.astype(str)),
                    ]
                )
                u = ix[idx]
                at_hit = index.get_indexer(list(zip(z["tick"][u], z["i"][u], z["j"][u])))
                assert (at_hit >= 0).all()
                h = g.iloc[at_hit]
                weapon = h.weapon.str.removeprefix("weapon_")
                assert weapon.isin(GUNS).all()
                data[u] = np.c_[
                    h.health.to_numpy().clip(0, 100),
                    h.dmg_health,
                    h.hitgroup.eq("head"),
                    weapon.eq("awp"),
                    weapon.isin(["m4a1", "m4a1_silencer", "ak47", "aug", "sg556", "galilar", "famas"]),
                    weapon.isin(
                        [
                            "glock",
                            "hkp2000",
                            "usp_silencer",
                            "deagle",
                            "p250",
                            "elite",
                            "fiveseven",
                            "tec9",
                            "cz75a",
                            "revolver",
                        ]
                    ),
                ]
            np.savez(dest, ix=ix, data=data[ix])
        else:
            cache = np.load(dest)
            np.testing.assert_array_equal(ix, cache["ix"])
            data[ix] = cache["data"]
        if number % 10 == 9:
            print(number + 1, flush=True)
    assert (data >= 0).all()
    np.save(OUT / "allseverity-local.npy", data)
    print(len(data), (data[:, 0] == 0).sum())


if __name__ == "__main__":
    main()
