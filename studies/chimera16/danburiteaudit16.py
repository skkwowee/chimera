"""Danburite. Does turning towards estimated reports help prediction?

Score 2..8s first opposing gun casualty without a trade, plus none.
Retain intervening early failures in that denominator. Sum squares
over named players plus none. Series resampling with predictions fixed.
Strict first development read primary, spectator only.
"""

import pandas as pd
from danburitecheck16 import brier
from danburitescore16 import four, read, record, setup, states
from danburitesense16 import OUT, SPLIT, TEST, path


def main():
    _, b, u, frame, use = setup()
    y = b["victim"] * ~b["trade"]
    late = y * (b["delay"] >= 128)[:, None]

    def errors(q):
        return dict(
            late_safe=brier(q[:, 28:] - late),
            untraded=brier(q[:, :20:2] - y),
            trade=brier(q[:, 1:20:2] - b["victim"] * b["trade"]),
        ) | four(q[:, 24:28], states(b))

    rows = []
    for s in SPLIT:
        a = errors(read(u, s, "react", path))
        tests = {k: errors(read(u, s, k, path)) for k in ("visual",) + (TEST if s == "strict" else ())}
        record(rows, s, frame, use, a, tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "danburiteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='late_safe' and ref=='visual'").to_string(index=False))


if __name__ == "__main__":
    main()
