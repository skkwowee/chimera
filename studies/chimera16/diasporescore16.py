"""Diaspore. Shot history and action in the next second. Development.

Compare every clock including those with immediate action. Average
over all eligible decisions. First selects one read per round.
"""

import pandas as pd
from cassiteritenet16 import path as prior
from diasporefire16 import MAIN, TEST, path
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup


def main():
    _, b, u, frame, use = setup()
    y = b["y"].astype(float)

    def metrics(q, k):
        indexes = {"head": [3, 6, 5], "clock": [5, 3, 0], "gate": [0, 1, 2]}[k]
        out = {}
        for key, i, j in zip(("quiet", "retain", "first_pair"), indexes, [5, 3, 0], strict=True):
            d = q[..., i] - y[..., j]
            out[key] = brier(d)
            if key == "quiet":
                shooter, victim, side = parts(d)
                out.update(shooter=brier(shooter), victim=brier(victim), side=brier(side), event=d.sum(1) ** 2)
        if k == "gate":
            out["action"] = (q[..., 7].max(1) - (b["action"] < 64)) ** 2
        return out

    rows = []
    for s in SPLIT:
        p = read(b, s, "events", path)
        tests = dict(head=metrics(p, "head"), previous=metrics(read(b, s, "line", prior), "gate"))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(read(b, s, k, path), "head" if k == "direct" else "gate")
        record(rows, s, frame, use, metrics(p, "gate"), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diasporescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='first_pair' and ref=='blank'").to_string(index=False))


if __name__ == "__main__":
    main()
