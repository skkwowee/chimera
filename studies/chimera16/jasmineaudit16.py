"""Jasmine. Does the postplant correction survive equal round weights?

Sensitivity audit after inspecting Finish. Score all active postplant
kills, one vote per round and first crossing of a gap in T-win odds.
Also compare with the earlier Elderberry Clock estimate on identical
strict development pauses. The first postplant kill may be well into
the timer. Do not project results to all plants. No outcome selected
for the warning. All clocks and rollups are retrospective estimates.
"""

import numpy as np
import pandas as pd
from elderberryvalue16 import history
from heatherscore16 import OUT, SPLITS, bootstrap, development, first, load


def main():
    z, _ = load()
    d = development()[0]
    z["open"] = z["remaining"] > 0
    ids, _, age, *_ = history(z, d)
    time = np.full(len(z["r"]), -1.0)
    time[ids] = age
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
            i = f["idx"]
            np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
            np.testing.assert_array_equal(z["kills"][i], f["kills"])
            k = np.flatnonzero(z["plant"][i])
            bank = {key: f[key][k] for key in ["cross", "finish", "roster", "apply", "access", "product_finish"]}
        j = i[k]
        if s == "strict":
            with np.load(OUT / "elderberryvalue-strict-local.npz") as f:
                np.testing.assert_array_equal(z["kills"], f["kills"])
                np.testing.assert_allclose(bank["access"], f["access"][j], atol=1.0e-7)
                bank["clock"] = f["clock"][j]
            # Replace Access in the old Cross mixture by Clock.
            bank["replaced"] = bank["cross"] + (bank["clock"] - bank["access"]) * 0.5
            bank["average"] = (bank["clock"] + bank["finish"]) * 0.5
        assert all(np.isfinite(v).all() and v.min() >= -1.0e-8 and v.max() <= 1.0000001 for v in bank.values())
        r = z["r"][j]
        tick = z["tick"][j]
        y = d.win.to_numpy(float)[r]
        idx = np.arange(len(k))
        live = z["live"][j].reshape(-1, 2, 5).sum(2)
        elapsed = time[j]
        assert (elapsed >= 0).all() and live.min() > 0
        who = z["i"][j]
        change = bank["finish"] - bank["cross"]
        groups = dict(
            all=idx,
            equal_round=idx,
            first=first(r, tick, -j),
            early=idx[elapsed < 15],
            middle=idx[(elapsed >= 15) & (elapsed < 25)],
            late=idx[elapsed >= 25],
            t_kill=idx[who < 5],
            ct_kill=idx[who >= 5],
            last_t=idx[live[:, 0] == 1],
            last_ct=idx[live[:, 1] == 1],
        )
        for q in (0.03, 0.08):
            pick = idx[abs(change) >= q]
            if len(pick):
                groups[f"shift_{q:.2f}"] = pick[first(r[pick], tick[pick], abs(change[pick]))]
        for scope, b in groups.items():
            if len(b) < 15:
                continue
            rid, group, count = np.unique(r[b], return_inverse=True, return_counts=True)
            even = scope == "equal_round"

            def avg(x, even=even, b=b, group=group, count=count):
                return np.bincount(group, x[b]) / count if even else x[b]

            rr = rid if even else r[b]
            stat = bootstrap(d, rr)
            for ref in bank:
                if ref == "finish":
                    continue
                q = bank[ref]
                p = bank["finish"]
                if ref == "average":
                    q, p = p, q
                old, score = avg((y - q) ** 2), avg((y - p) ** 2)
                delta = old - score
                g = pd.factorize(d.series.iloc[rr])[0]
                by = np.bincount(g, delta)
                size = np.bincount(g)
                keep = np.argsort(-by)[3:]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref="finish" if ref == "average" else ref,
                        model="average" if ref == "average" else "finish",
                        rounds=len(rid),
                        n=len(delta),
                        base=old.mean(),
                        score=score.mean(),
                        **stat(delta),
                        omit3=by[keep].sum() / size[keep].sum(),
                        obs=avg(y).mean(),
                        forecast=avg(p).mean(),
                        prior=avg(q).mean(),
                        moved=avg(abs(p - q)).mean(),
                        correct=avg(((p >= 0.5) == y).astype(float)).mean(),
                        earlier=avg(((q >= 0.5) == y).astype(float)).mean(),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "jasmineaudit.csv", index=False, float_format="%.10f")
    print(table.query('split=="strict" and ref=="cross"').to_string(index=False))


if __name__ == "__main__":
    main()
