"""Future-only label audit of first directed spotting relative to firearm damage."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from perception16 import channels
from spots16 import FIELD, DemoParser, sources


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    info = channels(h, True)
    g = np.load(OUT / "blastgeom-local.npz")
    side = np.arange(10) // 5
    r, a, b = np.where(
        (g["count"][:n] == 1)
        & info["available"][:n, -1]
        & (info["flash"][:n, -1, :, None] <= 0)
        & (side[:, None] != side)
        & np.isfinite(g["recent_gap"][:n])
    )
    demos = (dev.series.astype(str) + "/" + dev.demo).to_numpy()
    clear = info["unimpaired"][:n, -1] & (side[:, None] != side) & np.isin(demos, demos[r])[:, None, None]
    cr, ca, cb = np.where(clear)
    r, a, b = np.r_[r, cr], np.r_[a, ca], np.r_[b, cb]
    gap = g["recent_gap"][r, a, b]
    spots = np.load(OUT / "spots-local.npy", mmap_mode="r")
    names = (dev.series.astype(str) + "/" + dev.demo).to_numpy()[r]
    first = np.full(len(r), 999)
    checked = np.zeros(len(r), bool)
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        with np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz")) as smoke:
            starts, ends = smoke["rounds"][dev["round"].to_numpy()[r[ix]] - 1].T
        now = starts + 64 * dev.seconds.to_numpy()[r[ix]]
        ticks = np.unique(np.r_[starts, (now[:, None] + np.arange(65)).ravel()]).astype(int)
        roster = DemoParser(str(path)).parse_ticks(["team_num", "health", FIELD], ticks=ticks.tolist())
        roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for j, start, stop, t in zip(ix, starts, ends, now, strict=True):
            s = roster.loc[start]
            ids = [p for team in (2, 3) for p in sorted(s.index[(s.team_num == team) & (s.health > 0)])]
            assert len(ids) == 10
            times = np.arange(t, min(t + 64, stop) + 1, dtype=int)
            state = roster.reindex(pd.MultiIndex.from_product([times, [ids[a[j]], ids[b[j]]]]))
            hp = state.health.to_numpy().reshape(-1, 2)
            if not np.isfinite(hp).all():
                assert np.isinf(gap[j])
                first[j] = -1
                checked[j] = True
                continue
            np.testing.assert_array_equal(hp[0], h[r[j], -1, [a[j], b[j]], 5])
            direct = np.array([isinstance(v, list) and ids[a[j]] in v for v in state[FIELD].iloc[1::2]]) & (hp > 0).all(
                1
            )
            assert direct[0] == spots[r[j], -1, a[j], b[j]]
            if direct.any():
                first[j] = direct.argmax()
            checked[j] = True
        print(checked.sum(), len(r), flush=True)
    assert checked.all()
    assert len(r) > 0
    assert (first == 0).any() and ((first > 0) & (first <= 64)).any()
    np.savez(OUT / "blastspot-labels-local.npz", r=r, a=a, b=b, first=first, gap=gap)


if __name__ == "__main__":
    main()
