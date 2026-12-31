"""Offline trade replay intervals. Count each return death once. Development only."""

from collections import defaultdict

import numpy as np
import pandas as pd
from worldreturncal16 import OUT, calibrate, joint, main, top


def study(d, u, i, k, now, own, other, peer, designs, y, delay, *, extension=None):
    z = designs["paths"]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    t = d.kill_tick.to_numpy()
    v = d.fallen.to_numpy()
    start = d.round_start.to_numpy()
    end = d.round_end.to_numpy()
    order = np.lexsort((t, rnd))
    lookup = {(rnd[j], t[j]): j for j in order}
    assert len(lookup) == len(d)
    events = defaultdict(list)
    chains = defaultdict(list)
    for j in order:
        if y[j] == 10:
            continue
        r = rnd[j]
        finish = t[j] + delay[j]
        assert finish <= end[j]
        events[r].append((t[j], finish, k[j]))
        nxt = lookup.get((r, finish))
        if nxt is not None:
            assert k[nxt] == y[j] and v[nxt] == k[j]
            if y[nxt] < 10:
                chains[r].append((t[j], finish, finish + delay[nxt], k[j], k[nxt]))
    total = sum(len({(b, c) for a, b, c in ev}) for ev in events.values())
    links = sum(len({(b, c, h, l) for a, b, c, h, l in ev}) for ev in chains.values())
    print("returns and linked pairs", total, links, flush=True)

    def measure(idx, pre, merge):
        return score_windows(make_windows(idx, pre, merge))

    def make_windows(idx, pre, merge):
        windows = []
        for j in idx:
            r = rnd[j]
            a = max(start[j], t[j] - pre)
            b = min(end[j], t[j] + 384 - pre)
            if merge and windows and windows[-1][0] == r and windows[-1][2] >= a:
                windows[-1][2] = max(windows[-1][2], b)
            else:
                windows.append([r, a, b])
        return windows

    def score_windows(windows):
        found = set()
        double = set()
        empty = 0
        seconds = 0
        for r, a, b in windows:
            seconds += (b - a) / 64
            hits = {(r, finish, killer) for first, finish, killer in events[r] if a <= first and finish <= b}
            empty += not hits
            found.update(hits)
            double.update(
                (r, mid, finish, h, l) for first, mid, finish, h, l in chains[r] if a <= first and finish <= b
            )
        return dict(
            clips=len(windows),
            seconds=seconds,
            empty=empty,
            returns=len(found),
            chains=len(double),
            per_minute=60 * len(found) / seconds,
        )

    if extension is not None:
        return extension(d, u, i, z, y, delay, series, ids, rnd, t, start, end, order, score_windows, lookup)
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        p = joint(z, u, i, y, series, fold)
        pick, _ = top(p)
        conf = calibrate(z, u, i, y, series, fold, ids, p)[:, 1]
        for cut in (0.3, 0.4, 0.5, 0.6):
            eligible = order[conf[order] >= cut]
            first = eligible[np.unique(rnd[eligible], return_index=True)[1]]
            for mode, idx, pre, merge in [
                ("first", first, 64, False),
                ("all", eligible, 64, False),
                ("merged", eligible, 64, True),
                ("centered", eligible, 192, True),
            ]:
                rows.append(
                    dict(
                        split=split,
                        threshold=cut,
                        policy=mode,
                        total=total,
                        links=links,
                        alerts=len(idx),
                        correct=(pick[idx] == y[idx]).sum(),
                        rounds=len(first),
                        **measure(idx, pre, merge),
                    )
                )
        print(split, rows[-6:], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldreturnclip16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main(extension=study)
