"""Hold poses fixed across neighboring smoke states to audit apparent openings."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from smokerays16 import crosses


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    x = development()[1][:n, -9:]
    info = np.load(OUT / "pastview-local.npz")
    smoke = info["smoke"][:n]
    ok = (
        np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n].any(-1)
        & info["view"][:n]
        & (info["flash"][:n, :, :, None] <= 0)
    )
    side = np.arange(10) // 5
    r, t, a, b = np.where(ok[:, :-1] & ok[:, 1:] & smoke[:, :-1] & ~smoke[:, 1:] & (side[:, None] != side))
    frames = []
    for (series, demo), ix in dev.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            table = dict(z)
        for k in np.flatnonzero(np.isin(r, ix)):
            row = dev.iloc[r[k]]
            start, stop = table["rounds"][row["round"] - 1]
            at = start + row.seconds * 64 - 32 * (8 - t[k])
            events = sorted(
                (u, kind, key, pt)
                for kind in ("start", "end")
                for u, key, *pt in table[kind]
                if start <= u <= min(stop, at + 32)
            )

            def current(tick, events=events):
                active = {}
                for u, kind, key, pt in events:
                    if u > tick:
                        break
                    if kind == "start":
                        active[key] = (u, pt)
                    else:
                        active.pop(key, None)
                return {key: pt for key, (u, pt) in active.items() if tick - u < 23 * 64}

            old, new = current(at), current(at + 32)

            def blocked(delta, cloud, k=k):
                return bool(cloud) and crosses(x[r[k], t[k] + delta], list(cloud.values()))[a[k], b[k]]

            assert blocked(0, old) and not blocked(1, new)
            expired = {key for u, kind, key, _ in events if kind == "end" and u > at}
            gone = {key: pt for key, pt in old.items() if key in expired}
            pose = not blocked(1, old)
            removal = not blocked(0, new)
            if removal and not pose and blocked(0, gone) and blocked(1, gone):
                mode = "expiry"
            elif pose and not removal:
                mode = "movement"
            else:
                mode = "mixed"
            frames.append(dict(window=r[k], series=series, mode=mode, last=t[k] == 7, step=t[k]))
    frame = pd.DataFrame(frames)
    out = (
        frame.groupby(["mode", "last"])
        .agg(pairs=("step", "size"), windows=("window", "nunique"), series=("series", "nunique"))
        .reset_index()
    )
    print(out.to_string(index=False))
    out.to_csv(OUT / "clearcause.csv", index=False)


if __name__ == "__main__":
    main()
