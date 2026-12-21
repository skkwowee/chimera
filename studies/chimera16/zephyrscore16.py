"""Score the shot clock, response and round value under fixed development folds.

All rows refer to personal updates. Multiple eligible teammates, repeated
injuries and clocks from a round can recur. First is the first estimated
contact among eligible updates in each round with player slot tie break.
No observed future gun event determines eligibility. Fixed uses the
same overall firing estimate as Trace while varying the timing shape.
The sequence forecasts integrate all paths at the pause. Compare with
the direct head of the same network, a direct-only network with the
same twelve targets and a winner-only fit. Yarn and linear Zephyr
comparisons are restricted to matching strict folds. Bootstrap 10,000
series draws at fixed forecasts. Positive gains favor the second model.
"""

import numpy as np
import pandas as pd
import zephyrnet16 as net
from history16 import OUT, development
from shoalscore16 import checks
from wakeview16 import take
from zephyrgrid16 import FILE, SPLITS, TASKS


def read():
    with np.load(FILE) as f:
        z = {k: f[k] for k in f.files if k != "x" and not k.startswith("use_")}
    with np.load(OUT / "yarnview-local.npz") as f:
        t = dict(f)
    for k in ("r", "e", "i", "age"):
        np.testing.assert_array_equal(z[k], t[k])
    return z, t


def sample(z, s, key):
    with np.load(net.path(s, key)) as f:
        ix = f["idx"]
        use = z[s + "_test"].any(0)[z["demo"]]
        np.testing.assert_array_equal(ix, np.flatnonzero(use))
        return ix, {k: f[k].astype(float) for k in f.files if k != "idx"}


def response(u):
    p = u["tick"]
    q = u["response"]
    a = u["end"]
    return dict(
        first=1 - p[:, 16],
        instant=p[:, 0],
        soon=p[:, 1:4].sum(1),
        slow=p[:, 4:16].sum(1),
        trade=q[:, 4],
        kill=q[:, 3:].sum(1),
        death=a[:, 2:].sum(1),
        win=a[:, 1::2].sum(1),
    )


def fixed(u, rate):
    v = u[:, :16]
    scale = v.sum(1, keepdims=True)
    shape = np.divide(v, scale, out=np.full_like(v, 1 / 16), where=scale > 0)
    return np.c_[shape * rate[:, None], 1 - rate]


def firstmask(t):
    used = take(t, t["seen"], np.zeros(len(t["r"])))
    f = np.zeros(len(t["r"]), bool)
    f[used] = True
    return f


def score(d, z, t, s, rows):
    ix, trace = sample(z, s, "trace")
    y = dict(zip(TASKS, z["tasks"][ix].T, strict=True))
    r = z["r"][ix]
    frame = d.iloc[r].reset_index(drop=True)
    clock = np.eye(17)[z["clock"][ix]]
    react = np.eye(5)[z["response"][ix]]
    end = np.eye(4)[z["end"][ix]]
    rate = 1 - trace["tick"][:, 16]
    bank = {}
    timing = {}
    stages = {}

    def direct(k, p):
        bank[k] = {j: np.square(y[j] - v) for j, v in p.items() if j in y}
        assert all(np.isfinite(cost).all() and cost.max() <= 1 + 1e-6 for cost in bank[k].values())

    def multi(a, b):
        return np.square(a - b).sum(1)

    def add(k, u):
        direct(k, dict(zip(TASKS, u["direct"].T, strict=True)))
        if "tick" not in u:
            return
        direct(k + "_path", response(u))
        p = u["tick"]
        timing[k] = dict(time=multi(p, clock), fixed=multi(fixed(p, rate), clock), none=(p[:, 16] - clock[:, 16]) ** 2)
        stages[k] = dict(
            response=multi(u["response"], react),
            end=multi(u["end"], end),
            live_kill=(u["hit_survive"] - y["kill"] * (1 - y["death"])) ** 2,
            trade_win=(u["trade_win"] - y["trade"] * y["win"]) ** 2,
        )

    add("trace", trace)
    for k in net.MAIN + (net.TEST if s == "strict" else ()):
        if k != "trace":
            add(k, sample(z, s, k)[1])
    pairs = [("plain", "present"), ("plain", "trace"), ("present", "trace")]
    more = [("direct", "trace"), ("trace", "trace_path"), ("direct", "trace_path"), ("plain_path", "trace_path")]
    if s == "strict":
        for key in ("now", "solo", "no_track", "no_fire", "round", "focus"):
            pairs.append((key, "trace"))
        pairs.extend([("peer", "plain"), ("stale", "plain")])
        with np.load(OUT / "zephyrview-pred-local.npz") as f:
            direct("ridge", dict(dict(f), death=f["death_risk"]))
        direct("yarn", dict(t, death=t["death_risk"]))
        p = np.column_stack([t["tick_p"], t["none"]])
        timing["yarn"] = dict(
            time=multi(p, clock), fixed=multi(fixed(p, rate), clock), none=(p[:, 16] - clock[:, 16]) ** 2
        )
        more.extend([("yarn", "trace"), ("ridge", "trace"), ("ridge", "trace_path")])
    ratepairs = pairs + ([("yarn", "trace")] if s == "strict" else [])
    inview = t["seen"][ix]
    subset = dict(all=r >= 0, seen=inview, first=firstmask(t)[ix])
    if s == "strict":
        subset.update(
            new=t["opened"][ix],
            held=inview & t["prev_seen"][ix],
            hidden=~inview,
            live=inview & t["ally_live"][ix],
            lost=inview & ~t["ally_live"][ix],
        )
    for scope, mask in subset.items():
        tests = pairs + more
        if scope not in ("seen", "all", "first"):
            tests = [("plain", "trace"), ("present", "trace"), ("trace", "trace_path"), ("ridge", "trace")]
        checks(rows, s, frame, scope + "_timing", timing, ratepairs, mask, "clock")
        checks(rows, s, frame, scope + "_joint", stages, pairs, mask, "clock")
        for name in TASKS:
            keys = {k: {name: v[name]} for k, v in bank.items() if name in v}
            use = [(a, b) for a, b in tests if a in keys and b in keys]
            if name == "win" and s == "strict":
                use.extend([("winner", "trace_path"), ("winner", "trace")])
            checks(rows, s, frame, scope, keys, use, mask, "clock")


def main():
    d = development()[0]
    z, t = read()
    rows = []
    for s in SPLITS:
        score(d, z, t, s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "zephyrscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
