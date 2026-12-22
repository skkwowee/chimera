"""Piedmontite. Check whether time budgets improve the learned sequence.

Primary comparison at +32 for first casualty Brier, against the same
network without the two exposure offsets. Measure firing, both damage
horizons, count, trade and eventual winner at all three ages. Read
existing matched Zoisite predictions and require a strict refit to
reproduce them exactly. Series intervals hold predictions fixed.
Development spectator replay only.
"""

import numpy as np
import pandas as pd
from clinozoisitescore16 import OUT, bootstrap, costs, development, load, predict, prices_by_age, read, transfer, truth
from piedmontitenet16 import SPLITS, TEST, align, path
from zoisitenet16 import path as ref

MAIN = ("budget", "ready")


def main():
    z = transfer(load())
    d = development()[0]
    info = align(z)
    old_info = align(z, True)
    y = truth(z)
    scope = {}
    for age in (0, 16, 32):
        all_ = np.flatnonzero(z["age"] == age)
        order = all_[np.lexsort((all_, z["tick"][all_], z["r"][all_]))]
        first = order[np.r_[True, np.diff(z["r"][order]) != 0]]
        for group, ids in dict(all=all_, first=first).items():
            m = ids[y["any"][ids] > 0]
            scope[age, group] = ids, bootstrap(d, z["r"][ids]), m, bootstrap(d, z["r"][m])
    sub = {}
    live = z["ten_live"]
    for a in (0, 16, 32):
        use = live & (z["age"] == a)[:, None]
        for k, mask in dict(
            players=use,
            locked=use & info["loaded"] & (info["wait"] > 32),
            changed=use & (info["gun"] != old_info["gun"]),
            shooter=use & (np.arange(10) == z["ten_k"][:, None]),
            helper=use & (np.arange(10) // 5 == z["side"][:, None]) & (np.arange(10) != z["v"][:, None]),
        ).items():
            if mask.any():
                sub[a, k] = mask, bootstrap(d, z["r"][np.where(mask)[0]])
    rows = []
    for s in SPLITS:
        rates = prices_by_age(z, s)
        for k in MAIN + (TEST[1:] if s == "strict" else ()):
            raw = read(z, ref(s, k) if k == "ready" else path(s, k))
            if (s, k) == ("strict", "ready"):
                check = read(z, path(s, k))
                for name, val in raw.items():
                    np.testing.assert_array_equal(val, check[name])
            p = predict(z, raw, rates)
            err = costs(z, y, p)
            if k == "budget":
                best = err
                full = p
                continue
            for (age, group), (ix, stat, m, rank) in scope.items():
                if group != "all" and k not in MAIN:
                    continue
                for task, v in err.items():
                    active = task == "rank"
                    ids = m if active else ix
                    a, b = best[task][ids], v[ids]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=group,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **(rank(a - b) if active else stat(b - a)),
                        )
                    )
                if k == "ready":
                    old = (rates[age][0] - y["win"][z["age"] == age]) ** 2
                    b = old[ix - np.flatnonzero(z["age"] == age)[0]]
                    a = best["win"][ix]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=group,
                            ref="material",
                            task="win",
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **stat(b - a),
                        )
                    )
            for (a0, group), (mask, stat) in sub.items():
                for task in ("shot", "fast", "hit", "trade", "death"):
                    a, b = [(pred[task][mask] - y[task][mask]) ** 2 for pred in (full, p)]
                    rows.append(
                        dict(
                            split=s,
                            age=a0,
                            scope=group,
                            ref=k,
                            task=task,
                            n=len(a),
                            score=a.mean(),
                            base=b.mean(),
                            **stat(b - a),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "piedmontitescore.csv", index=False, float_format="%.10f")
    print(out.query("age==32 and scope=='all' and ref=='ready' and task=='first'").to_string(index=False))


if __name__ == "__main__":
    main()
