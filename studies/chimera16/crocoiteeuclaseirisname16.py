"""Join pickup event identities to development T slots. Future events are labels only."""

import numpy as np
from crocoiteeuclasegaleground16 import DROP, ground
from crocoiteeuclasegaleitems16 import OUT, ROOT, DemoParser, load, tasks

FILE = OUT / "crocoiteeuclaseirisname-local.npz"


def parse(path, starts):
    parser = DemoParser(str(path))
    ev = parser.parse_event("bomb_pickup")
    roster = parser.parse_ticks(["team_num", "health"], ticks=starts.tolist())
    roster = roster[(roster.team_num == 2) & (roster.health > 0)]
    ids = np.array([sorted(roster.loc[roster.tick == t, "steamid"]) for t in starts], dtype=np.uint64)
    assert ids.shape == (len(starts), 5)
    if len(ev):
        ev = ev.sort_values("tick")
        return ids, ev.tick.to_numpy(int), ev.user_steamid.fillna(0).to_numpy(np.uint64)
    return ids, np.array([], int), np.array([], np.uint64)


def main():
    b, z, d, _ = load()
    active, _ = ground(b, z)
    s = b["s"]
    r, t, start = [z[k][s] for k in ("r", "t", "start")]
    root = ROOT.parent / "crocoiteeuclaseirisname"
    root.mkdir(exist_ok=True)
    lag = np.full(len(t), 321)
    slot = np.full(len(t), -1)
    tie = np.zeros(len(t), bool)
    for i, (path, file, a) in enumerate(tasks()):
        cache = root / file.name
        ix = np.flatnonzero(np.isin(r, a["r"]) & active)
        if not len(ix):
            continue
        starts = np.unique(start[ix])
        if not cache.exists():
            ids, ticks, who = parse(path, starts)
            temp = cache.with_suffix(".tmp.npz")
            np.savez(temp, ids=ids, ticks=ticks, who=who, starts=starts)
            temp.replace(cache)
        with np.load(cache) as f:
            np.testing.assert_array_equal(f["starts"], starts)
            ids, ticks, who = f["ids"], f["ticks"], f["who"]
        j = np.searchsorted(ticks, t[ix], "right")
        delta = np.r_[ticks, 10**9][j] - t[ix]
        ok = delta <= np.minimum(320, z["remaining"][s[ix]])
        use = ix[ok]
        k = j[ok]
        lag[use] = delta[ok]
        tie[use] = np.r_[ticks, 10**9][k + 1] == ticks[k]
        matched = ids[np.searchsorted(starts, start[use])] == who[k, None]
        slot[use] = np.where(matched.any(1), matched.argmax(1), -1)
        print(i, len(use), matched.any(1).sum(), flush=True)
    with np.load(DROP) as f:
        np.testing.assert_array_equal(lag <= 320, active & f["recovered"])
    bad = (lag <= 320) & ((slot < 0) | ~b["alive"][np.arange(len(t)), slot])
    print("bad, tied", bad.sum(), tie.sum())
    assert bad.sum() <= 5
    np.savez(FILE, slot=slot, lag=lag, valid=active & ~bad & ~tie)


if __name__ == "__main__":
    main()
