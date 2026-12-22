"""Independent event replay for Almandine. Build outcomes in
chronological order with sets, then cross-check every player's
timing, identity, direction, conversion and fate against training.
"""

import numpy as np
from almandinenet16 import OUT, labels, load, targets
from yarrowscore16 import truth


def main():
    z, v = load()
    t = targets(z)
    all_rows = np.arange(len(z["i"]))
    paths = truth(z, t, all_rows)
    _, turn, damage = labels(z, v, t)
    turn = turn.cpu().numpy()
    damage = damage.cpu().numpy()
    assert np.array_equal(turn, z["turn"])
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    rounds = {}
    for r, tick, a, b, w, k, hp in events.tolist():
        if k == 1 or (k == 0 and w > 0 and a >= 0 and b >= 0 and a // 5 != b // 5 and hp > 0):
            rounds.setdefault(r, []).append((tick, k, a, b, w))
    for group in rounds.values():
        group.sort()
    total = hits = tied = 0
    for j in np.flatnonzero(z["active"]):
        start = z["tick"][j]
        table = {}
        deaths = {}
        for tick, kind, x, y, w in rounds.get(z["r"][j], []):
            if tick <= start:
                continue
            if tick > start + 256:
                break
            if kind == 1:
                deaths[y] = (tick, x, w)
            elif tick <= start + 128:
                for slot in (x, y):
                    when, duels = table.setdefault(slot, (tick, set()))
                    if tick == when:
                        duels.add((x, y))
        for s in np.flatnonzero(z["live"][j]):
            total += 1
            tick, pairs = table.get(s, (start + 129, set()))
            assert tick - start == t["lag"][j, s]
            code = 140
            if len(pairs) == 1:
                hits += 1
                x, y = pairs.pop()
                stop = tick + 128

                def death(actor, stop=stop, deaths=deaths):
                    if actor not in deaths or deaths[actor][0] > stop:
                        return None, False, None
                    when, source, w = deaths[actor]
                    return when, source >= 0 and source // 5 != actor // 5 and w > 0, source

                fall, gun, _ = death(x)
                lost, converted, killer = death(y)
                solo = converted and killer == x
                fate = (4 if solo else 2 if converted else 0) + int(fall is not None)
                if solo and gun and lost < fall:
                    fate = 6
                code = (70 if tick - start >= 32 else 0) + (35 if s == y else 0) + 7 * ((x if s == y else y) % 5) + fate
            elif len(pairs) > 1:
                tied += 1
            assert code == t["code"][j, s]
            elapsed = tick - start
            late = code == 140 or elapsed > 32
            if elapsed == 32 and code < 140:
                code -= 70
            assert code == damage[j, s]
            assert paths[j, s] == code + (71 * turn[j, s] if late else 0)
    print(total, hits, tied, flush=True)


if __name__ == "__main__":
    main()
