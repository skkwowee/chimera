"""Wavellite. Reconstruct every first local interaction separately
from raw ticks. Verify Variscite's unique global first contact in each
case and that one actor cannot have more than one mutual first pair.
"""

import numpy as np
from variscitenet16 import targets as global_task
from wavellitenet16 import OUT, A, B, K, V, load, targets


def main():
    z, _ = load()
    t = targets(z)
    g = global_task(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    count = matched = tied = other = 0
    for j in np.flatnonzero(z["active"]):
        shots = {}
        events = {}
        dead = {}
        for _, tick, x, y, w, k, hp in ev[lo[j] : hi[j]]:
            dt = tick - z["tick"][j]
            if not 0 < dt <= 448:
                continue
            if k == 1 and y >= 0:
                dead[y] = (dt, x if x >= 0 and w and x // 5 != y // 5 else -1)
            if not w or x < 0 or dt > 320:
                continue
            if k == 2:
                shots[x] = min(shots.get(x, 321), dt)
            if k == 0 and hp > 0 and y >= 0 and x // 5 != y // 5:
                events.setdefault(dt, set()).add((x, y))
        used = set()
        for p in np.flatnonzero(t["valid"][j]):
            count += 1
            a, b = A[p], B[p]
            value = 44
            for dt in sorted(events):
                meet = [(x, y) for x, y in events[dt] if x in (a, b) or y in (a, b)]
                if not meet:
                    continue
                assert t["lag"][j, p] == dt
                if any({x, y} != {a, b} for x, y in meet):
                    value = 42 + int(dt >= 64)
                    other += 1
                elif len(meet) > 1:
                    tied += 1
                else:
                    assert not ({a, b} & used)
                    used.update([a, b])
                    x, y = meet[0]
                    lead = min(dt, shots.get(x, 321), shots.get(y, 321))
                    assert t["lead"][j, p] == lead
                    phase = int(dt >= 64) + int(lead >= 64)
                    last = dt + 128
                    left, reply = dead.get(x, (449, -1))
                    right, who = dead.get(y, (449, -1))
                    if right > last or who < 0:
                        end = int(left <= last)
                    elif who != x:
                        end = 2 + int(left <= last)
                    elif left > last:
                        end = 4
                    elif right < left and reply >= 0:
                        end = 6
                    else:
                        end = 5
                    value = 14 * phase + 7 * int(x >= 5) + end
                break
            assert t["code"][j, p] == value
        e = g["edge"][j]
        if e < 50:
            x, y = V[e], K[e]
            p = min(x, y) * 5 + max(x, y) % 5
            assert t["code"][j, p] == 14 * g["phase"][j] + 7 * int(x >= 5) + g["end"][j]
            matched += 1
    print("pairs, global matches, two-way ties, outsider", count, matched, tied, other)


if __name__ == "__main__":
    main()
