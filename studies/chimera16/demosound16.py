"""Latest recorded step and non-step player_sound per half second. No listener receipts."""

import numpy as np
import pandas as pd
from fireclock16 import OUT, DemoParser, development, rounds, sources


def extract(path, rows, h):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    starts = np.array([s for s, _ in pairs])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    sound = demo.parse_event("player_sound", player=["X", "Y", "Z"])
    buf = np.zeros((len(rows), 8, 10, 2, 6), dtype="f")
    if not isinstance(sound, pd.DataFrame) or sound.empty:
        return buf
    sound = sound.drop_duplicates(["tick", "user_steamid", "step"], keep="last")
    roster = demo.parse_ticks(["team_num", "health"], ticks=np.unique(np.r_[starts, now]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    for k, ix in rows.groupby("round").indices.items():
        s, end = pairs[k - 1]
        first = roster.loc[s]
        ids = [sorted(first.index[(first.team_num == team) & (first.health > 0)]) for team in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        order = ids[0] + ids[1]
        hp = roster.health.reindex(pd.MultiIndex.from_product([now[ix], order])).to_numpy().reshape(-1, 10)
        np.testing.assert_array_equal(hp, h[ix, -1, :, 5])
        ev = sound[(sound.tick >= s) & (sound.tick <= end)].sort_values("tick", kind="stable")
        lag = now[ix, None] - ev.tick.to_numpy()[None]
        r, e = np.where((lag >= 0) & (lag < 256))
        if not len(r):
            continue
        delay = lag[r, e].astype(int)
        slot = pd.Index(list(map(str, order))).get_indexer(ev.user_steamid.astype(str))[e]
        assert (slot >= 0).all()
        step = ev.step.to_numpy(dtype=int)[e]
        key = (ix[r], 7 - delay // 32, slot, step)
        np.add.at(buf[..., 0], key, 1)
        # Only the last event in each bin contributes coordinates.
        flat = np.ravel_multi_index(key, buf.shape[:-1])
        _, last = np.unique(flat[::-1], return_index=True)
        last = len(flat) - 1 - last
        payload = ev[["radius", "user_X", "user_Y", "user_Z"]].to_numpy()[e[last]]
        buf.reshape(-1, 6)[flat[last], 1:] = np.c_[delay[last] % 32, payload]
    assert np.isfinite(buf).all()
    return buf


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    folder = OUT / "demosound_cache"
    folder.mkdir(exist_ok=True)
    events = np.zeros((len(d), 8, 10, 2, 6), dtype="f")
    done = np.zeros(len(d), bool)
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        file = folder / (name.replace("/", "_") + ".npy")
        if not file.exists():
            np.save(file, extract(path, d.iloc[ix], h[ix]))
        events[ix] = np.load(file)
        assert not done[ix].any()
        done[ix] = True
        print(done.sum(), len(d), events[ix, ..., 0].sum((0, 1, 2)), flush=True)
    assert done.all()
    np.savez(
        OUT / "demosound-local.npz",
        events=events,
        available=pd.Series(events[..., 0].sum((1, 2, 3))).groupby(names).transform("sum").to_numpy() > 0,
    )


if __name__ == "__main__":
    main()
