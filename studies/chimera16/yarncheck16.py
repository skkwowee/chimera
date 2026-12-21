"""Do the win gains survive conservative shifts and alternate metrics?

Use the held Relay short adjustment and earlier Wake forecast on
exactly the same development pauses. Bound the change per pause,
restrict to first clock, omit extreme forecasts, or restrict to close
calls. Report proper log loss with a fixed floor and classification
error alongside Brier. Review weights are recalculated within subsets.
All checks are exploratory with pointwise series intervals.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import WIN
from oaknet16 import SPLITS
from shoalscore16 import checks


def metrics(y, p):
    u = p.clip(1e-6, 1 - 1e-6)
    return dict(brier=(p - y) ** 2, logloss=-np.log(np.where(y, u, 1 - u)), error=((p >= 0.5) != y).astype(float))


def run(d, s, policy, rows):
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        r = f["r"]
        p = f["relay_short"] @ WIN
        two = f["relay"] @ WIN
    with np.load(OUT / f"wakeflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        ref = f["watch"] @ WIN
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
    change = p - ref
    pred = dict(
        watch=ref, one=p, two=two, cap=ref + change.clip(-0.01, 0.01), half=ref + 0.5 * change, blend=0.5 * (p + two)
    )
    bank = {k: metrics(y, v) for k, v in pred.items()}
    for name, m in dict(
        all=r >= 0,
        first=first,
        central=abs(ref - 0.5) < 0.4,
        close=abs(ref - 0.5) < 0.10,
        outside=abs(ref - 0.5) >= 0.4,
        moved=abs(change) > 0.01,
    ).items():
        pairs = [("watch", k) for k in pred if k != "watch"] if name == "all" else [("watch", "one"), ("watch", "cap")]
        checks(rows, s, frame, name, bank, pairs, m, policy)


def main():
    d = development()[0]
    rows = []
    for s in SPLITS:
        for policy in ("clock", "review"):
            run(d, s, policy, rows)
    pd.DataFrame(rows).to_csv(OUT / "yarncheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
