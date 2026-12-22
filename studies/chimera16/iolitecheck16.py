"""Iolite. Test short-memory attention against fixed snapshots.

Match timing-aware and pooled history by player and head, plus
controls for shuffled time, misassigned histories, older intervals,
movement, pulse and line removal. Pulse ablation removes the extra
history's step and gun channels. Base is the separate equal-width
zero, hazard the prespecified primary comparison.
"""

import pandas as pd
from ioliteatt16 import TEST, path
from iolitescore16 import OUT, SPLIT, data, read, record, scope, scores


def main():
    rows = []
    z = data()
    use = scope(z)
    for s in SPLIT:
        a = read(z, s, "attend", path)
        q = scores(z, a)
        baseline = scores(z, read(z, s, "hazard"))
        record(rows, z, s, "attend", "hazard", q, baseline, use)
        record(rows, z, s, "attend", "heads", q, scores(z, a, True), use)
        for k in ("mean",) + (TEST if s == "strict" else ()):
            other = scores(z, read(z, s, k, path))
            record(rows, z, s, "attend", k, q, other, use)
            if k == "mean":
                record(rows, z, s, "mean", "hazard", other, baseline, use)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "iolitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='late_safe' and model=='attend' and ref=='hazard'").to_string(index=False))


if __name__ == "__main__":
    main()
