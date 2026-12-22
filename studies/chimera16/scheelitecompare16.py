"""Scheelite. Per-race geometry controls with masked direct outcomes.

All Line models use the same shortened training budget. Compare the
additional line across all scoring options with removing it, assigning
the wrong player, or holding positions static. Development.
"""

import pandas as pd
from scheeliteline16 import TEST, path
from scheelitescore16 import OUT, SPLIT, metrics, read, record, setup


def main():
    z, b, u, fr, use = setup()
    assess = metrics(b, z, u)
    rows = []
    for s in SPLIT:
        p = read(u, s, "line", path)
        tests = dict(head=assess(p, "head"))
        for k in ("blind", "cycle") + (TEST if s == "strict" else ()):
            tests[k] = assess(read(u, s, k, path), "head" if k == "direct" else "line")
        record(rows, s, fr, use, assess(p, "line"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scheelitecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='scorer' and ref=='blind'").to_string(index=False))


if __name__ == "__main__":
    main()
