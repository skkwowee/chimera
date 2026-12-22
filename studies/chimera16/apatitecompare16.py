"""Apatite. Shot timing vs matched-width ablations. Development."""

import pandas as pd
from apatiteburst16 import MAIN, TEST, path
from apatitescore16 import OUT, SPLIT, read, save, score, setup


def main():
    _, b, u, frame, use = setup()
    rows = []
    for s in SPLIT:
        p = read(b, s, "burst", path)
        tests = dict(head=score(b, p, True), cross=score(b, read(b, s, "cross")), blank=score(b, read(b, s, "blank")))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = score(b, read(b, s, k, path), k == "direct")
        save(rows, s, frame, use, b, score(b, p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apatitecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='pair' and ref=='zero'").to_string(index=False))


if __name__ == "__main__":
    main()
