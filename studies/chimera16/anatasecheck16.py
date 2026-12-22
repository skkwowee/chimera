"""Anatase. Recheck action value against a decoupled direct head.

Free allows separate damage logits with the same initialization for
the two direct tasks. Active adds identity and movement of opponents
who fired or stepped after the death. Peer rotates activity. Measures
use the same clocks and series uncertainty. Development only.
"""

import pandas as pd
from anataseactive16 import path
from anatasescore16 import OUT, SPLIT, data, errors, masks, read, record


def main():
    z = data()
    scope = {k: v for k, v in masks(z).items() if k in ("all", "first")}
    rows = []
    for s in SPLIT:
        a = read(z, s, "active", path)
        b = read(z, s, "free", path)
        primary = errors(z, a)
        record(rows, z, s, "active", "direct", primary, errors(z, a, True), scope)
        record(rows, z, s, "free", "direct", errors(z, b), errors(z, b, True), scope)
        record(rows, z, s, "active", "free", primary, errors(z, b), scope)
        if s == "strict":
            for k in ("nostep", "nogun", "peer", "plain"):
                record(rows, z, s, "active", k, primary, errors(z, read(z, s, k, path)), scope)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anatasecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='pair' and ref=='free'").to_string(index=False))


if __name__ == "__main__":
    main()
