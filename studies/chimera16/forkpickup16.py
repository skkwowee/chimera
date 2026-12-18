"""Retrospective audit of the last available forecast before death-linked drops."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from social16 import peer_index


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    d = d.iloc[:n]
    live = h[:n, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :5, 0]
    carrier = inv.argmax(1)
    valid = (inv.sum(1) == 1) & (h[:n, -1, 0, 13] == 0)
    delay = np.load(OUT / "outcomes-local.npz")["when"][:n]
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[:n, -1]
    eligible = np.load(OUT / "forkpath-local.npz")["source"][:n] > 0
    records = []
    for (series, demo), group in d.groupby(["series", "demo"]):
        drops = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        for number, tick, a, death, wait, b, tie, end in drops:
            if not death or tie:
                continue
            sub = group[group["round"] == number]
            gap = tick - 64 * sub.seconds.to_numpy()
            ids = sub.index.to_numpy()
            use = valid[ids] & (carrier[ids] == a) & (gap > 0) & (gap <= 320)
            if not use.any():
                continue
            i = ids[use][gap[use].argmin()]
            assert delay[i, a] == tick - 64 * d.seconds.iloc[i]
            support = live[i].copy()
            support[a] = False
            friends = np.flatnonzero(support[:5])
            if not len(friends):
                continue
            assert b < 0 or b in friends
            peers = peer_index(support[None])[0]
            nav = paths[i, :, a, 3]
            nearest = friends[nav[friends].argmin()]
            row = dict(
                fork=eligible[i],
                players=len(friends),
                near=nav[nearest] < 500,
                complete=end > 128,
                quick=0 < wait <= 128,
                eventual=wait > 0,
                win=d.win.iloc[i],
                chance=1 / len(friends),
            )
            for key, v in [
                ("nav", nav),
                ("straight", paths[i, :, a, 0]),
                ("reverse", paths[i, a, :, 3]),
                ("rotated", nav[peers]),
            ]:
                row[key] = friends[v[friends].argmin()] == b
            records.append(row)
    frame = pd.DataFrame(records)
    rows = []
    for name, group in [("all", frame), ("fork", frame[frame.fork]), ("two_seconds_left", frame[frame.complete])]:
        for label, f in [("all", group), ("near", group[group.near]), ("far", group[~group.near])]:
            choice = f[f.eventual & (f.players >= 2)]
            rows.append(
                dict(
                    scope=name,
                    subset=label,
                    drops=len(f),
                    quick=f.quick.sum(),
                    eventual=f.eventual.sum(),
                    wins=f.win.sum(),
                    choices=len(choice),
                    **{k: choice[k].mean() for k in ("chance", "nav", "straight", "reverse", "rotated")},
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "forkpickup.csv", index=False)


if __name__ == "__main__":
    main()
