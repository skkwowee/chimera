"""Iolite. Compare cross-team survival gating and net penalties.

Signed error is squared deviation of the difference between forecast
side counts from the actual difference. All scores reuse Iolite folds
and series resampling. Exploratory development only.
"""

import pandas as pd
from iolitelife16 import MAIN, TEST, path
from iolitescore16 import OUT, SPLIT, data, read, record, scope, scores


def main():
    rows = []
    z = data()
    use = scope(z)
    for s in SPLIT:
        a = read(z, s, "hazard")
        baseline = scores(z, a)
        direct = scores(z, a, True)
        for k in MAIN + (TEST[1:] if s == "strict" else ()):
            q = scores(z, read(z, s, k, path))
            record(rows, z, s, k, "hazard", q, baseline, use)
            if k in MAIN:
                record(rows, z, s, k, "heads", q, direct, use)
            if k == "gate":
                gate = q
            if k == "peer":
                record(rows, z, s, "gate", k, gate, q, use)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ioliteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='late_safe_net' and model=='gate' and ref=='hazard'").to_string(index=False))


if __name__ == "__main__":
    main()
