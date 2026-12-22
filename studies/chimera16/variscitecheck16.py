"""Variscite. Independently reconstruct the 1051-way target by event order.
Also verify the first 128 ticks against an existing Dahlia injury label.
"""

import numpy as np
from variscitenet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    ties = clean = prior = count = 0
    for j in np.flatnonzero(z["active"]):
        clock = z["tick"][j]
        impacts = {}
        shots = {}
        deaths = {}
        for _, tick, a, b, gun, kind, hp in ev[lo[j] : hi[j]]:
            delta = tick - clock
            if not 0 < delta <= 448:
                continue
            if kind == 1 and b >= 0:
                assert b not in deaths
                deaths[b] = (delta, a if a >= 0 and gun and a // 5 != b // 5 else -1)
            if gun and a >= 0:
                if kind == 2:
                    shots[a] = min(shots.get(a, 449), delta)
                if kind == 0 and hp and b >= 0 and b // 5 != a // 5 and delta <= 320:
                    impacts.setdefault(delta, set()).add((a, b))
        bad = 1050
        mark = 100
        if impacts:
            tick = min(impacts)
            pairs = impacts[tick]
            if len(pairs) > 1:
                ties += 1
            else:
                a, b = pairs.pop()
                edge = a * 5 + b % 5
                lead = min(tick, shots.get(a, 449), shots.get(b, 449))
                assert t["lag"][j] == tick and t["lead"][j] == lead
                if tick <= 128:
                    mark = edge + 50 * int(tick >= 64)
                phase = int(tick >= 64) + int(lead >= 64)
                last = tick + 128
                left, who = deaths.get(a, (449, -1))
                right, other = deaths.get(b, (449, -1))
                if right > last or other < 0:
                    label = int(left <= last)
                elif a != other:
                    label = 2 + int(left <= last)
                elif left > last:
                    label = 4
                elif right < left and who >= 0:
                    label = 6
                else:
                    label = 5
                bad = 350 * phase + 7 * edge + label
                if phase == 2:
                    clean += 1
                    prior += int(z["i"][j] in (a, b))
        assert mark == z["marks"][j, 0]
        assert t["code"][j, 0] == bad
        count += 1
    print("checked, ties, clean, killer involved", count, ties, clean, prior)


if __name__ == "__main__":
    main()
