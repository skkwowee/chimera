"""Spectator-only replay ranking. Distinguish a sight line toward
the old location from a sight line toward the living opponent."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitekornerupinehandoff16 import FILE, LANE


def main():
    rows = []
    with np.load(FILE) as a, np.load(LANE) as b:
        off = b["off"]
        v = b["frozen"]
        actual = b["actual"]
        initial = v[:, 0]
        q = a["q"]
        y = a["y"]
        partner = np.repeat((initial[:, None] & ~v).reshape(-1, 4, len(off)).any(1), 4, axis=0)
        valid = np.repeat(initial.reshape(-1, 4).any(1), 4)
        for event, col, mask, target in (
            ("location", 4, ~initial, v),
            ("moving", 5, ~initial, actual),
            ("relief", 9, ~initial & valid, v & partner),
        ):
            first = np.where(target & ~initial[:, None], off, 999).min(1)
            np.testing.assert_array_equal(first[mask] < 999, y[mask, col])
            for split in ("strict", "teams", "maps"):
                for mode in ("full", "solo", "base"):
                    p = a[split + "_" + mode][:, col]
                    order = np.where(mask, p, -1).reshape(-1, 4).argmax(1) + np.arange(len(a["s"])) * 4
                    possible = order[mask[order]]
                    for cut in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                        j = possible[p[possible] >= cut]
                        if not len(j):
                            continue
                        hit = j[first[j] < 999]
                        where = np.searchsorted(off, first[hit])
                        moving = actual[hit, where]
                        rows.append(
                            dict(
                                split=split,
                                design=mode,
                                event=event,
                                cut=cut,
                                eligible=len(possible),
                                alerts=len(j),
                                coverage=len(j) / len(a["s"]),
                                forecast=p[j].mean(),
                                precision=len(hit) / len(j),
                                false_alarms=len(j) - len(hit),
                                lead=np.median(first[hit] - 32) / 64 if len(hit) else np.nan,
                                half=(first[hit] >= 64).sum(),
                                moving=moving.sum(),
                                kills=y[hit, 11].sum(),
                            )
                        )
                        if (event, split, mode, cut) == ("location", "strict", "solo", 0.3):
                            for t in [*hit[~moving][:3], *hit[moving][:3], *j[first[j] == 999][:2]]:
                                print(q[t], a["u"][t], p[t], off[v[t]], off[actual[t]], y[t, 11])
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupinereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
