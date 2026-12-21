"""Isolate which first-kill updates feed through to the round.

Reuse the new second-link hazard, order and squad-size payoff with
each held first forecast. Swap occurrence, pair and direction one at
a time around the earlier pressure and geometry model. A separate
diagnostic gives the realized first two labels to the held value model.
No realized outcome enters any deployable probability.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from edgejoint16 import combine
from edgepick16 import sides
from firstrike16 import I
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from replymix16 import load
from replypayoff16 import details
from scipy.special import expit, logit
from volleyfirst16 import folds
from volleygrid16 import SECOND, read
from volleyjoint16 import STATE, encode
from volleyvalue16 import observed


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    t = read()
    r = t["r"]
    y = d.win.to_numpy()[r]
    g, _ = data()
    pre, raw, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    np.testing.assert_array_equal(r, g["r"])
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    v, _, impact, _, _ = details(g, h)
    train = np.c_[x, (v * encode(t)[0][:, :, None]).sum(1), observed(t, impact)]
    k = x.shape[1]
    j = k + v.shape[2]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        original = load("replypayoff", split, ix)
        direction = load("reticledir", split, ix)
        trigger = load("triggerjoint", split, ix)
        pooled = trigger["pooled"]
        with np.load(OUT / f"replymix-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], ix)
            single, two = f["single"], f["two"]
        effects = np.zeros_like(pooled)
        diagnostic = np.zeros(len(ix))
        for a, b in groups:
            m = fitlog(train[a], y[a])
            beta = m.coef_[0]
            base = x[b] @ beta[:k] + m.intercept_[0]
            values = v[b] @ beta[k:j]
            change = impact[b] @ beta[j:]
            loc = np.flatnonzero(b[use])
            diagnostic[loc] = m.predict_proba(train[b])[:, 1]
            effects[loc, 50] = expit(base)
            raw1 = base[:, None] + change
            part = single[loc] * expit(raw1 + values[:, 1 + I // 5])
            for start in range(0, len(loc), 320):
                sl = slice(start, start + 320)
                z = raw1[sl, :, None] + values[sl][:, STATE] + change[sl][:, SECOND]
                part[sl] += (two[loc[sl]] * expit(z)).sum(2)
            effects[loc, :50] = part / pooled[loc, :50].clip(min=1e-70)

        def pieces(p):
            a, b = sides(p[:, :50])
            pair = a + b
            return pair.sum(1), pair / pair.sum(1, keepdims=True), a / pair.clip(min=1e-70)

        m0, p0, w0 = pieces(direction["support"])
        m1, p1, w1 = pieces(pooled)
        paths = dict(
            pressure=direction["support"],
            onset=combine(m1, p0, w0),
            rank=combine(m0, p1, w0),
            aim=combine(m0, p0, w1),
            both=combine(m1, p1, w0),
            numbers=pooled,
        )
        pred = {name: (effects * p).sum(1) for name, p in paths.items()}
        np.testing.assert_allclose(pred["numbers"], original["numbers"], atol=5e-8, rtol=0)
        pred.update({key: original[key] for key in ["support", "trigger", "direct", "state"]})
        pairs = (
            [("pressure", key) for key in ["state", "support", "direct", "trigger"]]
            + [(key, "pressure") for key in ["onset", "rank", "aim", "both", "numbers"]]
            + [("numbers", key) for key in ["state", "support", "direct", "trigger", "both"]]
        )
        np.savez(OUT / f"replyscale-{split}-local.npz", r=ix, effects=effects, **pred)
        frame = d.iloc[ix]
        w = weights(frame)
        for key, ref in pairs:
            rows.append(
                dict(task="pre", split=split, model=key, ref=ref, **compare(frame, y[use], pred[ref], pred[key], w))
            )
        rows.append(
            dict(
                task="known_labels",
                split=split,
                model="diagnostic",
                ref="numbers",
                **compare(frame, y[use], pred["numbers"], diagnostic, w),
            )
        )
        if split in ("maps", "teams"):
            with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
                p = f["base"]
            variants = dict(state=p)
            ok = (p[ix] > 0) & (p[ix] < 1)
            for key, q in pred.items():
                if key == "state":
                    continue
                copy = p.copy()
                copy[ix[ok]] = expit(logit(p[ix[ok]]) + 0.5 * (logit(q[ok]) - logit(pred["state"][ok])))
                variants[key] = copy
            for row in report(dev, split, variants, pairs):
                rows.append(dict(task="all", **row))
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replyscale.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
