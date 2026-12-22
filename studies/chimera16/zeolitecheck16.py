"""Zeolite. Reconstruct sets and first damage paths chronologically."""

import numpy as np
from zeolitenet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    rounds = {}
    for r, tick, a, b, w, k, hp in events.tolist():
        if k == 1 or (a >= 0 and w > 0 and (k == 2 or (k == 0 and hp > 0 and b >= 0 and b // 5 != a // 5))):
            rounds.setdefault(r, []).append((tick, k, a, b, w))
    for group in rounds.values():
        group.sort()
    ties = quiet = all_hits = 0
    for j in np.flatnonzero(z["active"]):
        start = int(z["tick"][j])
        shots = [set(), set()]
        hits = [{}, {}]
        dead = {}
        for at, event, a, b, w in rounds.get(z["r"][j], []):
            lag = at - start
            if lag <= 0:
                continue
            if lag > 448:
                break
            if event == 1:
                dead[b] = (lag, a, w)
            elif event == 2 and lag < 64:
                shots[a // 5].add(a)
            elif event == 0 and lag <= 320:
                hits[a // 5].setdefault(lag, set()).add((a, b))
        for side in range(2):
            members = shots[side]
            assert sum(1 << (a % 5) for a in members) == t["pattern"][j, side]
            u = min(hits[side], default=321)
            assert u == t["lag"][j, side]
            pairs = hits[side].get(u, set())
            code = 350
            if len(pairs) == 1:
                actor, victim = pairs.pop()
                all_hits += 1
                assert u >= 64 or actor in members
                quiet += int(not members)
                d, k, w = dead.get(victim, (999, -1, 0))
                fall, src, weapon = dead.get(actor, (999, -1, 0))
                lost = fall <= u + 128
                kill = d <= u + 128 and w > 0 and k >= 0 and k // 5 == side
                fate = int(lost) + 2 * int(kill) + 2 * int(kill and k == actor)
                if fate == 5 and fall > d and src >= 0 and src // 5 != side and weapon > 0:
                    fate = 6
                code = 175 * int(u >= 64) + 35 * (actor % 5) + 7 * (victim % 5) + fate
            elif len(pairs) > 1:
                ties += 1
            assert t["code"][j, side] == code
    print("team clocks, unique, quiet, tied", 2 * z["active"].sum(), all_hits, quiet, ties)


if __name__ == "__main__":
    main()
