"""Peony. Keeping the 5v4 advantage continuously versus at the endpoint.

After the first eligible development gun kill between two full sides,
record the first tick the killer's team loses numerical superiority.
Collapse simultaneous deaths and stop at eight seconds or round end.
A temporary tie counts even if reversed one tick later. Forecast this
throughout event with the peonyvalue16 method, reusing its folds and
fitting on all one-player leads. Also score the endpoint model without
refitting as a timing control. In the delayed panel a loss within two
seconds is a negative. All comparisons exploratory.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development
from peonyvalue16 import OUT, advantage, first, observed, predictors, read, truth


def paths(z, margin):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    lost = np.full(len(lo), 513)
    victim = np.full(len(lo), -1)
    restored = np.zeros(len(lo), bool)
    for k in np.flatnonzero(z["active"] & (z["left"] - z["right"] == 1)):
        _, tick, _, who, _, kind, _ = ev[lo[k] : hi[k]].T
        dt = tick - z["tick"][k]
        use = (dt > 0) & (dt <= 512) & (kind == 1) & (who >= 0)
        when = dt[use]
        own = who[use] // 5 == z["i"][k] // 5
        time, ix = np.unique(when, return_inverse=True)
        moves = np.bincount(ix, weights=np.where(own, -1.0, 1.0)).cumsum()
        assert (moves[-1] if len(moves) else 0) == margin[k]
        tie = time[moves < 0]
        if len(tie):
            lost[k] = tie[0]
            fail = who[use][(when == tie[0]) & own]
            victim[k] = int(z["i"][k] in fail)
            restored[k] = moves[-1] >= 0
    return lost, victim, restored


def main():
    z = read()
    control = predictors(z)[1]
    loss = observed(z)[1]
    actual, margin = truth(z)
    lost, who, back = paths(z, margin["bridge"])
    d = development()[0]
    rows = []
    for s in ("strict", "teams", "maps", "extra"):
        with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
            ix = f["idx"]
            np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        head = first(z["r"][ix], z["tick"][ix], -ix)
        g = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        u = ix[g]
        if s == "strict":
            assert len(u) == 1776
        stat = bootstrap(d, z["r"][u])
        endpoint = advantage(z, actual, control, s, ix, loss, margin)[0]["both"][g]
        if s == "strict":
            np.testing.assert_allclose(((endpoint - (margin["bridge"][u] >= 0)) ** 2).mean(), 0.1797916102, atol=1.0e-8)
        for key, fail in dict(ever=lost <= 512, late=(lost > 128) & (lost <= 512)).items():
            models, _ = advantage(z, actual, control, s, ix, loss, dict(bridge=-fail.astype(int)))
            y = fail[u]
            q = 1 - models["both"][g]
            assert np.isfinite(q).all()
            for ref in ["direct", "count", "team", "personal", "flow"] + (["snapshot"] if key == "ever" else []):
                base = 1 - (endpoint if ref == "snapshot" else models[ref][g])
                a = (base - y) ** 2
                b = (q - y) ** 2
                rows.append(
                    dict(
                        split=s,
                        task=key,
                        ref=ref,
                        n=len(g),
                        events=y.sum(),
                        recovered=(y & back[u]).sum(),
                        killer_lost=(y & (who[u] == 1)).sum(),
                        pred=q.mean(),
                        rate=y.mean(),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
            for cut in (0.25, 0.50):
                use = q >= cut
                positive = use & y
                if not use.any():
                    continue
                rate = bootstrap(d, z["r"][u[use]])(y[use].astype(float))
                rows.append(
                    dict(
                        split=s,
                        task=key,
                        ref="call",
                        cut=cut,
                        n=use.sum(),
                        events=positive.sum(),
                        recovered=(positive & back[u]).sum(),
                        killer_lost=(positive & (who[u] == 1)).sum(),
                        pred=q[use].mean(),
                        rate=y[use].mean(),
                        false=(use & ~y).sum(),
                        median=np.median(lost[u[positive]]) / 64 if positive.any() else np.nan,
                        one=(positive & (lost[u] >= 64)).sum(),
                        low=rate["low"],
                        high=rate["high"],
                    )
                )
            if s == "strict" and key == "ever":
                for test in (back[u], ~y, y & ~back[u]):
                    b = np.where(test, q, -1).argmax()
                    j = u[b]
                    print(
                        "example",
                        z["kills"][j],
                        d.iloc[z["r"][j]]["pair"],
                        d.iloc[z["r"][j]]["map"],
                        d.iloc[z["r"][j]]["round"],
                        q[b],
                        lost[j],
                        back[j],
                        d.iloc[z["r"][j]].win,
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "peonyhold.csv", index=False, float_format="%.10f")
    print(table.query("task=='ever' and ref=='count'").to_string(index=False))


if __name__ == "__main__":
    main()
