"""Quartz. Marginalize team paths for the T-win forecast.
Primary Trajectory versus Baseline strict all-clock win Brier.
Outcome drops player effects. Other comparisons exploratory.
Transfer half the change in probability to Jasmine Finish to
check against a stronger fixed reference on the same clocks.
"""

import numpy as np
import pandas as pd
from quartzscore16 import OUT, SPLITS, compare, development, evaluate, load, read, targets
from quartzwin16 import MAIN, TEST, path


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        heads = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, win = read(z, s, key, path)
            pool[key] = evaluate(z, t, i, q, win)
            heads[key] = win
        for key in ("direct", "relay"):
            i, q, win = read(z, s, key)
            pool[key] = evaluate(z, t, i, q, win)
        with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(i, f["idx"])
            anchor = f["finish"]
        transfer = (anchor + 0.5 * (heads["trajectory"] - heads["baseline"])).clip(0.001, 0.999)
        for key, p in [("finish", anchor), ("adjusted", transfer)]:
            pool[key] = [dict(win=(p - z["frame"].win.to_numpy(float)[i]) ** 2)] * 2
        tests = [("trajectory", key) for key in keys[1:] + ("direct", "relay")] + [("adjusted", "finish")]
        compare(z, d, i, s, pool, tests, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quartzstage.csv", index=False, float_format="%.10f")
    print(table.query('scope=="all" and task=="win" and ref=="baseline"').to_string(index=False))


if __name__ == "__main__":
    main()
