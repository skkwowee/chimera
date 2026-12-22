"""Benitoite. Strict and transfer scores for projected teammate cover."""

import pandas as pd
from benitoitecross16 import TEST, path
from benitoitescore16 import OUT, SPLIT, masks, read, record, saved, scores


def main():
    rows = []
    z = saved()
    scope = {k: v for k, v in masks(z).items() if k in ("all", "first")}
    for s in SPLIT:
        q = read(z, s, "cross", path)
        model = scores(z, q)
        record(rows, z, s, "cross", "head", model, scores(z, q, True), scope)
        for k in ("blank", "focus") + (TEST[1:] if s == "strict" else ()):
            ref = scores(z, read(z, s, k, path))
            record(rows, z, s, "cross", k, model, ref, scope)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benitoitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='clean' and ref=='blank'").to_string(index=False))


if __name__ == "__main__":
    main()
