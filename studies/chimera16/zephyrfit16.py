"""Restrict training and evaluation to current possible visual contact.

Compare the same eligibles with the broad models trained on all updates.
The pooled alternative averages Aim, Share and Trace predictions.
Use the same estimated clock, full competing outcome and marginal
losses as zephyrscore. Mix averages broad and pooled estimates.
First contact groups contain one prospectively selected update per
round. Timing fixed holds P(any qualifying shot by two seconds) equal
to the pooled estimate. All comparisons are exploratory, with paired
series intervals holding the predictions fixed.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from shoalscore16 import checks
from zephyrlens16 import MAIN, SPLITS, TEST, path
from zephyrscore16 import TASKS, firstmask, fixed, read, response, sample


def run(z, t, d, s, rows):
    u = z[s + "_test"].any(0)[z["demo"]] & z["seen"]
    idx = np.flatnonzero(u)
    r = z["r"][u]
    frame = d.iloc[r].reset_index(drop=True)
    pool = {}

    def fetch(k):
        with np.load(path(s, k)) as f:
            np.testing.assert_array_equal(idx, f["idx"])
            return {k: f[k].astype(float) for k in f.files if k != "idx"}

    for k in MAIN + (TEST if s == "strict" else ()):
        pool[k] = fetch(k)
    for key in ("plain", "trace"):
        ix, p = sample(z, s, key)
        m = z["seen"][ix]
        np.testing.assert_array_equal(ix[m], idx)
        pool["base" if key == "plain" else "broad"] = {k: v[m] for k, v in p.items()}

    def mean(keys):
        return {k: np.mean([pool[name][k] for name in keys], 0) for k in pool["trace"]}

    pool["pooled"] = mean(["aim", "share", "trace"])
    pool["mix"] = mean(["pooled", "broad"])
    y = dict(zip(TASKS, z["tasks"][u].T, strict=True))
    clock = np.eye(17)[z["clock"][u]]
    rate = 1 - pool["pooled"]["tick"][:, 16]

    def error(q):
        return {k: np.square(v - y[k]) for k, v in q.items() if k in y}

    scores = {}
    timing = {}
    for key, p in pool.items():
        scores[key] = error(dict(zip(TASKS, p["direct"].T, strict=True)))
        if "tick" not in p:
            continue
        scores[key + "_path"] = error(response(p))
        q = p["tick"]
        timing[key] = dict(time=np.square(q - clock).sum(1), fixed=np.square(fixed(q, rate) - clock).sum(1))
    pairs = [
        ("base", "pooled"),
        ("broad", "pooled"),
        ("aim", "share"),
        ("aim", "trace"),
        ("share", "trace"),
        ("broad", "trace"),
        ("broad", "mix"),
        ("pooled", "mix"),
    ]
    if s == "strict":
        pairs.extend((k, "aim" if k in ("drop_history", "substitute", "stale", "simple") else "trace") for k in TEST)
        with np.load(OUT / "zephyrview-pred-local.npz") as f:
            scores["ridge"] = error({k: f[k][idx] for k in f.files})
        raw = np.c_[t["tick_p"][idx], t["none"][idx]]
        timing["yarn"] = dict(time=np.square(raw - clock).sum(1), fixed=np.square(fixed(raw, rate) - clock).sum(1))
        pairs.extend([("yarn", "pooled"), ("yarn", "mix")])
        np.savez(OUT / "zephyrfit-local.npz", idx=idx, **pool["pooled"])
    extra = [
        ("independent", "trace"),
        ("trace", "trace_path"),
        ("pooled", "pooled_path"),
        ("broad_path", "pooled_path"),
        ("ridge", "pooled"),
        ("ridge", "mix"),
    ]
    for scope, mask in dict(
        seen=u[idx], first=firstmask(t)[idx], new=t["opened"][idx], held=t["prev_seen"][idx]
    ).items():
        checks(rows, s, frame, scope, timing, pairs, mask, "clock")
        for name in TASKS:
            book = {k: {name: v[name]} for k, v in scores.items() if name in v}
            tests = [(a, b) for a, b in pairs + extra if a in book and b in book]
            checks(rows, s, frame, scope, book, tests, mask, "clock")


def main():
    d = development()[0]
    z, t = read()
    rows = []
    for s in SPLITS:
        run(z, t, d, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "zephyrfit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
