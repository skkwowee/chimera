"""Topaz. Check decisive ticks, all gun identities and timing from raw deaths."""

import numpy as np
from topaznet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    count = names = cases = trades = through = 0
    for b in np.flatnonzero(z["active"]):
        clock = z["tick"][b]
        batch = {}
        shot = 1000
        for _, tick, x, v, g, kind, _ in ev[lo[b] : hi[b]]:
            when = tick - clock
            if kind == 2 and g and when > 0:
                shot = min(shot, when)
            if 0 <= when <= 448 and v >= 0 and kind == 1:
                batch.setdefault(when, {})[v] = x if g and x >= 0 and x // 5 != v // 5 else 10
        alive = set(np.flatnonzero(z["live"][b]))

        def margin(ids):
            return 2 * sum(j < 5 for j in ids) - len(ids)

        lead = margin(alive)
        ahead = len(batch.pop(0)) == 1 and lead == (1 if z["i"][b] < 5 else -1)
        assert t["ahead"][b] == ahead
        count += 1
        code = 720
        first = second = 50
        path = []
        for when, loss in sorted(batch.items()):
            for v in loss:
                alive.remove(v)
            now = margin(alive)
            if now != lead:
                path.append((when, now - lead, loss))
            lead = now
        if path and path[0][0] <= 320:
            when, delta, who = path[0]
            v = min(k for k in who if (k < 5) == (delta < 0))
            a = who[v] if len(who) == 1 else 10
            if a < 10:
                first = 5 * v + a % 5
            phase = 0 if when <= 63 else 1 + int(shot >= 64)
            end = 0
            reply = 449
            if abs(delta) != 1:
                end = 3
                reply = when
            elif len(path) > 1 and path[1][0] - when <= 128:
                reply, d2, casualties = path[1]
                end = 3 if (delta > 0) == (d2 > 0) else 2 - int(a in casualties)
                if first < 50 and len(casualties) == 1:
                    victim, source = next(iter(casualties.items()))
                    if source < 10:
                        names += 1
                        second = 5 * victim + source % 5
                        if ahead and v // 5 == z["i"][b] // 5:
                            cases += int(end < 3)
                            trades += int(victim == a)
                            through += int(end == 3)
            assert (when, reply, v, a, end) == tuple(t[k][b] for k in ("lag", "reply", "victim", "source", "end"))
            code = 240 * phase + 24 * v + 4 * (a % 5 if a < 10 else 5) + end
        assert (code, first, second) == tuple(t["code"][b, :3])
    print("checked, both named, recover, trade, through", count, names, cases, trades, through)


if __name__ == "__main__":
    main()
