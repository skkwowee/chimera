"""Beryl. Pivot with updated rays at the one-second decision.

Use a summed categorical Brier with an implied null class. Average
over eligible living players per pause then over pauses. Positive
paired gains favor Pivot. Resample series with predictions fixed.
"""

import pandas as pd
from almandinenet16 import OUT, SPLITS, load, targets
from almandinenet16 import path as old
from berylnet16 import MAIN, TEST, path
from rubyscore16 import development
from yarrowscore16 import evaluate
from yarrowscore16 import read as earlier


def read(z, s, key):
    if key == "original":
        return earlier(z, s, "pivot", old)
    return earlier(z, s, key, path)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        evaluate(rows, z, t, d, s, MAIN + ("original",) + (TEST if s == "strict" else ()), read)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "berylscore.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and task=='any'").to_string(index=False))


if __name__ == "__main__":
    main()
