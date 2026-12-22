"""Ruby. Check the first change and both endpoints independently by updating live rosters per tick."""

import numpy as np
from rubynet16 import OUT, load, targets


def main():
    z, _ = load()
    t = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    count = ties = even = 0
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
        count += 1
        tie = (starts[0] == starts[1]) and (ev[lo[b] : hi[b], 1] == clock).sum() == 1
        assert tie == t["even"][b]
        even += int(tie)
        moves = [p for p in history if p[0] <= 128 and p[1]]
        code = 720
        if moves:
            tick, delta, kills = moves[0]
            ties += int(len(kills) > 1)
            v = min(j for j in kills if (j >= 5) == (delta > 0))
            h = kills[v] if len(kills) == 1 else 10
            at2 = [p for p in history if p[0] <= 128][-1][1]
            end = 2 * int(at2 * delta > 0) + int(history[-1][1] * delta > 0)
            assert (tick, v, h, end) == (t["lag"][b], t["victim"][b], t["source"][b], t["end"][b])
            code = 240 * (int(tick > 32) + int(tick > 64)) + 24 * v + 4 * (5 if h == 10 else h % 5) + end
        assert code == t["code"][b, 0]
    print("pauses, multi, equal", count, ties, even)


if __name__ == "__main__":
    main()
