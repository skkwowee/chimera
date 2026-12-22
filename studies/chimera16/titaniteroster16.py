"""Titanite. Recover event identity from development demo pickups only.
All identities and times in this cache are outcomes. Freeze-end live
T rosters are sorted by Steam ID consistently with Diaspore.
"""

import numpy as np
from lazulitescore16 import OUT, setup
from zoisitekit16 import DemoParser, sources

FILE = OUT / "titaniteroster-events-local.npz"


def build():
    z, b, u, fr, _ = setup()
    t = z["tick"][u]
    keys = list(zip(z["r"][u], t - 32, z["initiator"][u], z["fallen"][u], strict=True))
    with np.load(OUT / "gentianvalue-events-local.npz") as f:
        index = {tuple(v): i for i, v in enumerate(f["kills"])}
        ids = np.array([index[a] for a in keys])
        wait = f["wait"][ids].astype(int) - 32
        use = (f["record"][ids, 0] == 1) & (wait > 0) & (wait <= 320)
    groups = fr.groupby(fr.series.astype(str) + "/" + fr.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    picker = np.full(len(u), -1)
    for m, (key, idx) in enumerate(groups.items(), 1):
        idx = idx[use[idx]]
        if not len(idx):
            continue
        with np.load(OUT / "smokecenters_local" / (key.replace("/", "_") + ".npz")) as f:
            start = f["rounds"][fr["round"].to_numpy()[idx] - 1, 0]
        parser = DemoParser(str(paths[key]))
        ev = parser.parse_event("bomb_pickup")
        roster = parser.parse_ticks(["team_num", "health"], ticks=np.unique(start).tolist())
        roster = roster[(roster.team_num == 2) & (roster.health > 0)]
        for i, s in zip(idx, start, strict=True):
            team = sorted(roster.loc[roster.tick == s, "steamid"].tolist())
            assert len(team) == 5
            choices = {
                team.index(int(a)) for a in ev.loc[ev.tick == t[i] + wait[i], "user_steamid"].dropna() if int(a) in team
            }
            if len(choices) == 1:
                picker[i] = choices.pop()
            else:
                print("unmatched", i, choices)
        if m % 5 == 1:
            print(m, key, flush=True)
    print("identified", use.sum(), np.bincount(picker + 1), flush=True)
    assert (picker[use] >= 0).all()
    return dict(u=u, wait=wait, picker=picker)


if __name__ == "__main__":
    result = build()
    if FILE.exists():
        with np.load(FILE) as prior:
            for k, x in result.items():
                np.testing.assert_array_equal(prior[k], x)
    else:
        np.savez_compressed(FILE, **result)
