"""Cassiterite. Compare two-kill forecasts before either event.

Score no event on all unresolved and short sequences. Second relates to
a specific pair at the second gun kill. Trade means that second kill
trades the first per Lazulite. Repeat has the same shooter twice.
Keep and survive concern the first shooter. Primary strict first second
pair score vs direct. All 51-class scores include none. Development.
"""

import numpy as np
import pandas as pd
from cassiteritenet16 import path as prior
from cassiteritenext16 import MAIN, TEST, path, target
from gapfresh16 import rotate
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup

TASK = ("first_pair", "second", "trade", "double", "answer", "fall", "repeat", "retain", "survive")


def main():
    _, b, u, fr, use = setup()
    y = target(b)[..., 3:]

    def metrics(p, direct=False):
        j = 9 if direct else 0
        d = p[..., j : j + 9] - y
        out = {key: brier(d[..., i]) for i, key in enumerate(TASK)}
        s, v, t = parts(d[..., 1])
        out.update(shooter=brier(s), victim=brier(v), side=brier(t), event=d[..., 1].sum(1) ** 2)
        return out

    rows = []
    for s in SPLIT:
        p = read(b, s, "chain", path)
        tests = dict(head=metrics(p, True))
        q = read(b, s, "line", prior)
        tests["gate"] = dict(retain=brier(q[..., 1] - y[..., 7]), first_pair=brier(q[..., 2] - y[..., 0]))
        a = p[..., 1].reshape(-1, 2, 5, 5)
        peer = rotate(b["live"]).reshape(len(u), 2, 5) % 5
        for label, alt in dict(
            attacker_swap=np.take_along_axis(a, peer[..., None], 2),
            defender_swap=np.take_along_axis(a, peer[:, ::-1, None, :], 3),
        ).items():
            tests[label] = dict(second=brier(alt.reshape(-1, 50) * b["possible"] - y[..., 1]))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            tests[k] = metrics(read(b, s, k, path), k == "direct")
        record(rows, s, fr, use, metrics(p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cassiteritecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='second' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
