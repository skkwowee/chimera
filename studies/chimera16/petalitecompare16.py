"""Petalite. Observer controls for the listener features. Development."""

import pandas as pd
from petaliteplus16 import TEST, path
from petalitescore16 import OUT, SPLIT, read, record, score, setup


def main():
    _, b, u, frame, use = setup()
    rows = []
    for s in SPLIT:
        q = read(u, s, "plus", path)
        tests = {k: score(b, read(u, s, k, path)) for k in ("wrong",) + (TEST if s == "strict" else ())}
        tests["race"] = score(b, read(u, s, "race")[..., :8])
        record(rows, s, frame, use, score(b, q), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "petalitecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='late_alone' and ref=='wrong'").to_string(index=False))


if __name__ == "__main__":
    main()
