"""Extend the scheduled grid only to additional local development plants. No holdouts."""

import numpy as np
from crocoiteeuclasespurdata16 import geometry, resources
from crocoiteeuclasewarpsample16 import OUT, data, store
from fuseclock16 import rounds


def main():
    b, d, src, n, f, a, count, route = data()
    covered = set(n["r"])
    with np.load(OUT / "fusekit-local.npz") as kit:
        starts = dict(zip(kit["r"], kit["tick"] - np.rint(kit["clock"] * 64).astype(int), strict=True))
    rows = []
    for r, start, bomb, x, e in rounds(d):
        if r in covered:
            continue
        attempt = np.flatnonzero(((x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)).any(1))
        stop = attempt[0] if len(attempt) else len(x) - 1
        for t in range(32, stop, 64):
            live = x[t, :, 0] > 0
            if not live[:5].any() or not live[5:].any():
                continue
            rows.append(
                dict(
                    r=r,
                    tick=start + t,
                    age=t,
                    elapsed=start + t - starts[r],
                    bomb=bomb,
                    x=x[t - np.array([32, 16, 8, 0])],
                    live=live,
                    cue=e[t - 31 : t + 1, :][:, :, [4, 6]],
                )
            )
    z = {k: np.array([v[k] for v in rows]) for k in rows[0]}
    print(len(rows), len(np.unique(z["r"])), np.mean(d.win.to_numpy()[np.unique(z["r"])]))
    line, path, _ = geometry(d, z["r"], z["x"][:, [0, -1], :, 2:5], z["bomb"])
    kit, gear = resources(d, z, z["live"])
    np.savez(store("expand"), **z, path=path, kit=kit, equipment=gear, line=line)


if __name__ == "__main__":
    main()
