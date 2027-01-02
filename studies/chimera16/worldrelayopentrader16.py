"""Development opening-death trader shortlist from strictly prior demo emissions."""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "outputs/chimera16"


def main():
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    assert np.all(np.diff(e[:, 0]) >= 0)
    data = []
    for block in np.split(e, np.flatnonzero(np.diff(e[:, 0])) + 1):
        _, t, a, b, gun, k, _ = block.T
        death = k == 1
        if not death.any():
            continue
        tick = t[death].min()
        first = np.flatnonzero(death & (t == tick))
        if len(first) != 1:
            continue
        i = first.item()
        killer, victim = a[i], b[i]
        if min(killer, victim) < 0 or killer // 5 == victim // 5 or not gun[i]:
            continue
        peers = np.arange(5) + 5 * (victim // 5)
        peers = peers[peers != victim]
        assert len(peers) == 4
        reply = death & (b == killer) & (t > tick) & (t <= tick + 192) & np.isin(a, peers)
        assert reply.sum() <= 1
        dt = (t[reply] - tick).item() if reply.any() else 999
        flags = []
        cues = []
        for cue in [(k == 2) & (gun == 1), k == 3, (k == 0) & (gun == 1) & (b == killer)]:
            seen = np.isin(peers, a[cue & (t >= tick - 32) & (t < tick)])
            cues.append(seen)
            flags.append((seen.sum(), np.isin(a[reply], peers[seen]).any()))
        seen = cues[0] & ~cues[2]
        flags.append((seen.sum(), np.isin(a[reply], peers[seen]).any()))
        data.append((dt, flags))
    rows = []
    for horizon in [32, 64, 192]:
        for j, name in enumerate(["fire", "step", "hurt_killer", "fire_no_hit_on_killer"]):
            n, hit = np.array([flags[j] for _, flags in data]).T
            traded = np.array([dt <= horizon for dt, _ in data])
            one = n == 1
            rows.append(
                dict(
                    ticks=horizon,
                    cue=name,
                    openings=len(data),
                    trades=traded.sum(),
                    single=one.sum(),
                    single_trades=(one & traded).sum(),
                    correct=(one & traded & (hit == 1)).sum(),
                    all_hits=hit[traded].sum(),
                    random_expected=n[traded].sum() / 4,
                )
            )
    with (OUT / "worldrelayopentrader16_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print((OUT / "worldrelayopentrader16_scores.csv").read_text())


if __name__ == "__main__":
    main()
