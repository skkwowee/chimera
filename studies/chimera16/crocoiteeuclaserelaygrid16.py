"""One-second postplant spectator grid with past-only poses and event histories."""

import numpy as np
from crocoiteeuclasenorthnav16 import store as north
from crocoiteeuclaserelayweight16 import panel, store
from fuseclock16 import rounds


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(north("nav")) as n:
        ids = np.where(keep & (plant <= 768))[0]
        indices = {n["r"][i]: i for i in ids}
        starts = n["start"]
    rows = []
    for r, start, bomb, x, e in rounds(d):
        if r not in indices:
            continue
        i = indices[r]
        attempt = np.flatnonzero(((x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)).any(1))
        stop = attempt[0] if len(attempt) else len(x) - 1
        for t in range(32, stop, 64):
            live = x[t, :, 0] > 0
            if not live[:5].any() or not live[5:].any():
                continue
            history = x[t - np.array([32, 16, 8, 0])]
            recent = e[t - 31 : t + 1, :][:, :, [4, 6]]
            # Only future fields below are labels.
            frames = t + np.arange(8, 65, 8)
            future = x[frames.clip(max=len(x) - 1)].copy()
            future[frames >= len(x)] = 0
            rows.append(
                dict(
                    r=r,
                    i=i,
                    tick=start + t,
                    elapsed=start + t - starts[i],
                    age=t,
                    bomb=bomb,
                    x=history,
                    cue=recent,
                    future=future,
                )
            )
    out = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    print(len(rows), len(np.unique(out["r"])), out["cue"].sum((0, 1, 2)))
    np.savez(store("grid"), **out)


if __name__ == "__main__":
    main()
