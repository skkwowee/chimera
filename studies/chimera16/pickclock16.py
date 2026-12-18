"""Cache primary pickup flags and strictly historical poses at event offsets."""

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, sources
from replyitems16 import PRIMARY


def extract(path, key, d, h):
    rounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start = rounds[:, 0]
    now = start[d["round"].to_numpy() - 1] + 64 * d.seconds.to_numpy(int)
    demo = DemoParser(str(path))
    ev = demo.parse_event("item_pickup", player=["X", "Y", "Z"])
    assert len(ev)
    ev = ev[ev.item.isin(PRIMARY)].drop_duplicates(["tick", "user_steamid", "item"]).sort_values("tick", kind="stable")
    lag = now[:, None] - ev.tick.to_numpy()[None]
    r, b = np.where((lag >= 0) & (lag < 256))
    t = ev.tick.to_numpy()[b]
    use = t > start[d["round"].to_numpy()[r] - 1] + 640
    r, b, t = r[use], b[use], t[use]
    times = t[:, None] + np.array([-32, -16, 0, 16, 32])
    complete = t + 32 < now[r]
    raw = demo.parse_ticks(
        ["team_num", "health", "X", "Y", "Z", "yaw", "pitch", "duck_amount"],
        ticks=np.unique(np.r_[start, now, times[complete].ravel()]).tolist(),
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    events = np.zeros((len(d), 8, 10, 6), dtype="f")
    poses = []
    for k, idx in d.groupby("round").indices.items():
        first = raw.loc[start[k - 1]]
        ids = [i for team in (2, 3) for i in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        hp = raw.health.reindex(pd.MultiIndex.from_product([now[idx], ids])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(hp, h[idx, -1, :, 5])
        u = np.flatnonzero(np.isin(r, idx))
        if not len(u):
            continue
        slots = pd.Index(list(map(str, ids))).get_indexer(ev.user_steamid.iloc[b[u]].astype(str))
        assert (slots >= 0).all()
        delay = now[r[u]] - t[u]
        bins = 7 - delay // 32
        loc = (r[u], bins, slots)
        np.add.at(events[..., 0], loc, 1)
        for a, j, g in zip(u, slots, bins, strict=True):
            event = ev.iloc[b[a]]
            events[r[a], g, j, 1:] = [(now[r[a]] - t[a]) % 32, event.silent, event.user_X, event.user_Y, event.user_Z]
            if complete[a]:
                sub = raw.reindex(pd.MultiIndex.from_product([times[a], ids]))
                pose = (
                    sub[["health", "X", "Y", "Z", "yaw", "pitch", "duck_amount"]]
                    .fillna(0)
                    .to_numpy(dtype="f")
                    .reshape(5, 10, 7)
                )
                poses.append((r[a], g, j, pose))
    assert np.isfinite(events).all()
    return events, poses


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    events = np.zeros((len(d), 8, 10, 6), dtype="f")
    done = np.zeros(len(d), bool)
    poses = {}
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert not done[ix].any()
        events[ix], parts = extract(path, name.replace("/", "_"), d.iloc[ix], h[ix])
        for r, g, j, p in parts:
            if events[ix[r], g, j, 0] == 1:
                poses[ix[r], g, j] = p
        done[ix] = True
        print(done.sum(), len(poses), flush=True)
    assert done.all()
    np.save(OUT / "pickclock-local.npy", events)
    np.savez(OUT / "pickpose-local.npz", index=np.array(list(poses)), pose=np.stack(list(poses.values())))


if __name__ == "__main__":
    main()
