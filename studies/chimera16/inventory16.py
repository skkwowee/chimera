"""Extract replay inventory history separately from future objective labels."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources

ITEMS = (
    "C4 Explosive",
    "Smoke Grenade",
    "Flashbang",
    "High Explosive Grenade",
    "Molotov",
    "Incendiary Grenade",
    "AWP",
    "AK-47",
    "M4A1-S",
    "M4A4",
    "Defuse Kit",
)


def extract(path, rows, h):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    starts = np.array([s for s, _ in pairs])
    now = starts[rows["round"].to_numpy() - 1] + 64 * rows.seconds.to_numpy()
    history = now[:, None] - 32 * np.arange(16, -1, -1)
    assert (history[:, -1] == now).all()
    ticks = np.unique(np.r_[starts, history.ravel()])
    roster = demo.parse_ticks(["team_num", "health", "inventory"], ticks=ticks.tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    inventory = np.zeros((*h.shape[:3], len(ITEMS)), np.uint8)
    objective = np.zeros((len(rows), 10, 2), np.int16)
    events = [demo.parse_event(event) for event in ("bomb_planted", "bomb_defused")]
    for k, ix in rows.groupby("round").indices.items():
        s, e = pairs[k - 1]
        first = roster.loc[s]
        order = [sorted(first.index[(first.team_num == side) & (first.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        ids = order[0] + order[1]
        times, back = np.unique(history[ix].ravel(), return_inverse=True)
        state = roster.reindex(pd.MultiIndex.from_product([times, ids]))
        select = back.reshape(len(ix), 17)
        hp = state.health.to_numpy().reshape(-1, 10)[select]
        np.testing.assert_array_equal(hp, h[ix, :, :, 5])
        counts = np.array(
            [
                [items.count(item) for item in ITEMS] if isinstance(items, list) else [0] * len(ITEMS)
                for items in state.inventory
            ],
            np.uint8,
        )
        inventory[ix] = counts.reshape(-1, 10, len(ITEMS))[select] * (hp > 0)[..., None]
        for channel, ev in enumerate(events):
            if not len(ev):
                continue
            for row in ev[(ev.tick >= s) & (ev.tick <= e)].itertuples():
                player = ids.index(int(row.user_steamid))
                delay = row.tick - now[ix]
                chosen = (delay > 0) & (delay <= 320)
                objective[ix[chosen], player, channel] = delay[chosen]
    return inventory, objective


def main():
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    cache = OUT / "inventory_local"
    cache.mkdir(exist_ok=True)
    inv = np.zeros((*h.shape[:3], len(ITEMS)), np.uint8)
    future = np.zeros((len(d), 10, 2), np.int16)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        file = cache / (name.replace("/", "_") + ".npz")
        if not file.exists():
            a, b = extract(path, d.iloc[ix], h[ix])
            np.savez(file, inventory=a, objective=b)
        with np.load(file) as saved:
            inv[ix], future[ix] = saved["inventory"], saved["objective"]
        done.add(name)
        print(len(done), names.nunique(), inv[ix, -1, :, 0].sum(), (future[ix] > 0).sum(), flush=True)
        if "--test" in sys.argv:
            print(inv[ix].sum((0, 1, 2)))
            return
    assert done == set(names)
    print(inv.sum((0, 1, 2)), (future > 0).sum((0, 1)))
    assert not inv[:, :, 5:, 0].any() and inv[:, :, :, 0].sum(2).max() <= 1
    assert not future[:, 5:, 0].any() and not future[:, :5, 1].any()
    assert not inv[h[:, :, :, 5] <= 0].any()
    np.save(OUT / "inventory-local.npy", inv)
    np.save(OUT / "objective-labels-local.npy", future)


if __name__ == "__main__":
    main()
