"""Quartz. Check both paths independently by updating live rosters per tick."""

import numpy as np
from quartznet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    count = ties = both = 0
    for b in np.flatnonzero(z["active"]):
        clock = z["tick"][b]
        batch = {}
        for _, tick, x, v, g, *_ in ev[lo[b] : hi[b]]:
            if 0 < tick - clock <= 512:
                batch.setdefault(tick - clock, {})[v] = x if g and x >= 0 and x // 5 != v // 5 else 10
        live = set(np.flatnonzero(z["live"][b]))
        starts = np.bincount(np.asarray(list(live)) // 5, minlength=2)
        history = []
        for tick, kills in sorted(batch.items()):
            for who in kills:
                live.remove(who)
            same = sum(j < 5 for j in live)
            lead = (same - starts[0]) - (len(live) - same - starts[1])
            history.append((tick, lead, kills))
        for side in range(2):
            count += 1
            trail = [(tick, margin * (-1) ** side, kills) for tick, margin, kills in history]
            bad = [event for event in trail if event[1] < 0]
            code = 240
            if bad:
                tick, _, kills = bad[0]
                victim = sorted(j for j in kills if j // 5 == side)
                ties += len(victim) > 1
                v = victim[0]
                h = kills[v]
                assert (tick, v, h) == (t["lag"][b, side], t["victim"][b, side], t["source"][b, side])
                even = [event for event in trail if event[0] > tick and event[1] >= 0]
                r = 0
                if even:
                    assert even[0][0] == t["back"][b, side]
                    r = 1 if trail[-1][1] < 0 else (2 if h in even[0][2] else 3)
                code = 48 * (v % 5) + 8 * (5 if h == 10 else h % 5) + 4 * int(tick > 128) + r
            assert code == t["code"][b, side]
        both += int(t["valid"][b].all())
    print("sides, ties, both lost ground", count, ties, both)


if __name__ == "__main__":
    main()
