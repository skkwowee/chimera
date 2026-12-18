"""At first shared exposure, compare simultaneous and staggered entries.

Two live teammates have the same enemy exposed now. Neither had that
exposure one second earlier. Zero vs one had it half a second earlier.
Use only damage between those three players after joint exposure. A tie
within the first 32-tick bin is unresolved. Movement is not intent.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    _, h, _, _ = development()
    h = h[:n, -9:]
    side = np.arange(10) // 5
    enemy = side[:, None] != side
    view = np.load(OUT / "pastview-local.npz")
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n].any(-1)
    possible = view["possible"][:n]
    live = h[..., 5] > 0
    allowed = enemy & live[:, :, :, None] & live[:, :, None, :]
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -8:] > 0
    future = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    # Historical frames 0..8, contact column 0 is (frame 0, frame 1].
    links = np.concatenate([prior, np.stack([(future > 32 * i) & (future <= 32 * (i + 1)) for i in range(4)], 1)], 1)
    keys = ["series", "demo", "round", "seconds"]
    previous = dev.set_index(keys).index.get_indexer(dev.assign(seconds=dev.seconds - 5).set_index(keys).index)
    results = []
    for mode, raw in dict(
        sight=possible, wall=rays, clear=rays & ~view["smoke"][:n] & (view["flash"][:n, :, :, None] <= 0)
    ).items():
        seen = raw & allowed
        count = seen.sum(2)
        r, t, v = np.where((count[:, 2:] == 2) & (count[:, 1:-1] < 2) & (count[:, :-2] == 0))
        t += 2
        peers = seen[r, t, :, v]
        keep = (seen[r, t - 1, :, v] & ~peers).sum(1) == 0
        r, t, v, peers = [z[keep] for z in (r, t, v, peers)]
        g, j = np.where(peers)
        assert len(g) == 2 * len(r)
        j = j.reshape(-1, 2)
        sync = count[r, t - 1, v] == 0
        old = seen[r[:, None], t[:, None] - 1, j, v[:, None]]
        step = np.where(old, t[:, None] - 1, t[:, None])
        position = h[r[:, None], step, j, :2]
        dist = np.linalg.norm(position - h[r[:, None], step - 1, j, :2], axis=2)
        moving = (dist >= 20).all(1)
        target_move = np.linalg.norm(h[r, t, v, :2] - h[r, t - 2, v, :2], axis=1)
        actual = possible[r[:, None], t[:, None], j, v[:, None]].all(1)
        rev = possible[r[:, None], t[:, None], v[:, None], j].any(1)
        delta = h[r[:, None], t[:, None], j, :2] - h[r, t, v, None, :2]
        unit = delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)
        angle = np.rad2deg(np.arccos((unit[:, 0] * unit[:, 1]).sum(1).clip(-1, 1)))

        def damage(reverse, j=j, v=v, t=t, r=r):
            i = j[:, :, None]
            b = v[:, None, None]
            if reverse:
                i, b = b, i
            return links[r[:, None, None], t[:, None, None] + np.arange(-2, 4), i, b]

        pair, solo = damage(False), damage(True)
        clean = ~(pair[:, :, :2] | solo[:, :, :2]).any((1, 2))
        # Resolve order at tick precision when the cached first hit on each
        # link has not already happened before the shared exposure.
        offset = (t + 2) * 32
        earlier = future[previous[r]]
        exact_ok = (previous[r] >= 0) | (t == 8)
        exact = []
        for src, dst in [(j, v[:, None]), (v[:, None], j)]:
            oldhit = earlier[np.arange(len(r))[:, None], src, dst]
            later = future[r[:, None], src, dst]
            exact_ok &= (t == 8) | (~((oldhit > 0) & (oldhit <= offset[:, None])).any(1))
            dt = (
                np.where((oldhit > 0) & (t[:, None] < 8), oldhit, np.where(later > 0, later + 320, 999))
                - offset[:, None]
            )
            exact.append(dt.min(1))
        for bins in (2, 4):

            def first(x, bins=bins):
                return np.where(x[:, :, 2 : 2 + bins].any(1), np.arange(bins), 99).min(1)

            coarse = first(pair), first(solo)
            both = pair[:, :, 2 : 2 + bins].any(2).all(1)
            for scope, flag in dict(
                all=r >= 0,
                clean=clean,
                moving=moving,
                clean_moving=clean & moving,
                stationary_target=moving & (target_move < 50),
                mutual=rev,
                wide=angle >= 30,
                cutoff=t == 8,
                exact=exact_ok,
                exact_clean=exact_ok & clean,
                exact_moving=exact_ok & clean & moving,
            ).items():
                sentinel = 999 if scope.startswith("exact") else 99
                a, b = (
                    [np.where(dt <= bins * 32, dt, sentinel) for dt in exact] if scope.startswith("exact") else coarse
                )
                if scope.startswith("exact"):
                    for tick, bin_time in zip((a, b), coarse, strict=True):
                        np.testing.assert_array_equal(
                            np.where(tick[flag] == 999, 99, (tick[flag] - 1) // 32), bin_time[flag]
                        )
                for name, mask in dict(sync=sync, stagger=~sync).items():
                    ix = flag & mask
                    if not ix.any():
                        continue
                    won = (ix & (a < b)).sum()
                    lost = (ix & (a > b)).sum()
                    results.append(
                        dict(
                            mode=mode,
                            seconds=bins / 2,
                            scope=scope,
                            entry=name,
                            events=ix.sum(),
                            windows=len(np.unique(r[ix])),
                            series=dev.series.iloc[r[ix]].nunique(),
                            pair_first=won,
                            solo_first=lost,
                            tie=(ix & (a == b) & (a != sentinel)).sum(),
                            neither=(ix & (a == sentinel) & (b == sentinel)).sum(),
                            pair_rate=won / ix.sum(),
                            decisive_rate=won / (won + lost) if won + lost else np.nan,
                            double=both[ix].sum(),
                            clear_before=clean[ix].mean(),
                            both_moving=moving[ix].mean(),
                            both_see=actual[ix].mean(),
                            target_sees=rev[ix].mean(),
                            mean_angle=angle[ix].mean(),
                        )
                    )
    table = pd.DataFrame(results)
    assert (table.events == table.pair_first + table.solo_first + table.tie + table.neither).all()
    table.to_csv(OUT / "syncpeek.csv", index=False)
    print(
        table[(table.seconds == 1) & table.scope.isin(["all", "clean", "moving", "clean_moving"])]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
