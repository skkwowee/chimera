"""Latest step onset per emitter with a complete response strictly before cutoff."""

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources


def extract(path, key, d, h):
    rounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start = rounds[:, 0]
    now = start[d["round"].to_numpy() - 1] + 64 * d.seconds.to_numpy(int)
    demo = DemoParser(str(path))
    ev = demo.parse_event("player_sound", player=["X", "Y", "Z"])
    if not isinstance(ev, pd.DataFrame) or ev.empty:
        return np.zeros((len(d), 10, 5), dtype="f"), np.zeros((len(d), 10, 4, 10, 6), dtype="f")
    ev = ev[ev.step].drop_duplicates(["tick", "user_steamid"], keep="last").sort_values("tick")
    ev = ev[ev.groupby("user_steamid").tick.diff().fillna(999) > 32]
    r, b = np.where(((lag := now[:, None] - ev.tick.to_numpy()[None]) >= 33) & (lag <= 128))
    t = ev.tick.to_numpy()[b]
    assert (t + 32 < now[r]).all()
    times = t[:, None] + np.array([-32, 0, 16, 32])
    assert (times[:, 0] >= start[d["round"].to_numpy()[r] - 1]).all()
    raw = demo.parse_ticks(
        ["team_num", "health", "X", "Y", "Z", "yaw", "duck_amount"],
        ticks=np.unique(np.r_[start, now, times.ravel()]).tolist(),
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    onset = np.zeros((len(d), 10, 5), dtype="f")
    pose = np.zeros((len(d), 10, 4, 10, 6), dtype="f")
    for k, idx in d.groupby("round").indices.items():
        first = raw.loc[start[k - 1]]
        ids = [i for team in (2, 3) for i in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        hp = raw.health.reindex(pd.MultiIndex.from_product([now[idx], ids])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(hp, h[idx, -1, :, 5])
        use = np.flatnonzero(np.isin(r, idx))
        if not len(use):
            continue
        slots = pd.Index(list(map(str, ids))).get_indexer(ev.user_steamid.iloc[b[use]].astype(str))
        assert (slots >= 0).all()
        _, last = np.unique((10 * r[use] + slots)[::-1], return_index=True)
        take = len(use) - 1 - last
        slot = slots[take]
        u = use[take]
        onset[r[u], slot] = np.c_[now[r[u]] - t[u], ev.iloc[b[u]][["radius", "user_X", "user_Y", "user_Z"]].to_numpy()]
        sub = raw.reindex(pd.MultiIndex.from_product([times[u].ravel(), ids]))
        pose[r[u], slot] = (
            sub[["health", "X", "Y", "Z", "yaw", "duck_amount"]].fillna(0).to_numpy(dtype="f").reshape(-1, 4, 10, 6)
        )
    assert np.isfinite(onset).all()
    return onset, pose


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    folder = OUT / "pulse_local"
    folder.mkdir(exist_ok=True)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".npz")
        if not file.exists():
            onset, pose = extract(path, key, d.iloc[ix], h[ix])
            np.savez_compressed(file, onset=onset, pose=pose)
        done.add(name)
        print(len(done), names.nunique(), flush=True)
    assert done == set(names)


if __name__ == "__main__":
    main()
