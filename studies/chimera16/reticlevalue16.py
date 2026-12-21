"""Transport changed first-direction odds through the held volley model.

Leave occurrence, pair choice, follow-up likelihood, second kill
ranker and named-casualty win fit fixed. Sum the conditional value
of each first shooter and opposing victim over all legal continuations.
Reweight by the alternative first-direction estimates. Ensure the
unchanged weights recover the prior win scores for every split.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from firstrike16 import I
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from reticledir16 import joint
from scipy.special import expit, logit
from volleyfirst16 import folds
from volleygrid16 import SECOND, read
from volleyjoint16 import STATE, encode
from volleyvalue16 import observed, participant


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    t = read()
    r = t["r"]
    g, _ = data()
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    damage = participant(g)
    train = np.c_[x, 3 * encode(t)[0][:, 1:], observed(t, damage)]
    k = x.shape[1]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)

        def cache(name, split=split, use=use):
            with np.load(OUT / f"{name}-{split}-local.npz") as f:
                np.testing.assert_array_equal(f["r"], r[use])
                return dict(f)

        original = cache("volleyvalue")
        table = cache("volleyjoint")
        direction = cache("reticledir")
        del direction["r"]
        if split == "strict":
            with np.load(OUT / "reticlechain-local.npz") as f:
                np.testing.assert_array_equal(r, f["r"])
                direction["chain"] = joint(direction["base"], f["chain"])
        effect = np.zeros((use.sum(), 51))
        for a, b in groups:
            m = b[use]
            reg = fitlog(train[a], y[a])
            beta = reg.coef_[0]
            base = x[b] @ beta[:k] + reg.intercept_[0]
            delta = damage[b] @ beta[k + 10 :]
            single = base[:, None] + delta
            values = 3 * np.r_[0, beta[k : k + 10]]
            part = table["single"][m] * expit(single + values[1 + I // 5])
            two = table["two"][m]
            for lo in range(0, len(part), 256):
                j = slice(lo, lo + 256)
                pair = single[j, :, None] + values[STATE] + delta[j][:, SECOND]
                part[j] += (two[j] * expit(pair)).sum(2)
            effect[m, :50] = part / direction["base"][m, :50].clip(min=1e-60)
            # Recover the single-precision no-event mass used in volleyjoint16.
            effect[m, 50] = expit(base) * table["full"][m, 0] / direction["base"][m, 50].clip(min=1e-60)
        pred = {name: (q * effect).sum(1) for name, q in direction.items()}
        np.testing.assert_allclose(pred["base"], original["named"], atol=1e-11, rtol=0)
        pred["state"] = original["base"]
        pred["direct"] = original["direct"]
        pred["wider"] = original["wider"]
        np.savez(OUT / f"reticlevalue-{split}-local.npz", r=r[use], effect=effect, **pred)
        contrasts = [("full", q) for q in pred if q != "full"] + [("support", "base"), ("clock", "base")]
        if "chain" in pred:
            contrasts.append(("chain", "base"))
        for pool, mask in [("both", use), ("core", r < n), ("extra", r >= n)] if split == "strict" else [("held", use)]:
            frame = d.iloc[r[mask]]
            wt = weights(frame)
            for name, ref in contrasts:
                rows.append(
                    dict(
                        task="pre",
                        pool=pool,
                        split=split,
                        model=name,
                        ref=ref,
                        **compare(frame, y[mask], pred[ref][mask[use]], pred[name][mask[use]], wt),
                    )
                )
        if split in ("maps", "teams"):
            with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
                p = f["base"]
            test = dict(state=p)
            ix = r[use]
            ok = (p[ix] > 0) & (p[ix] < 1)
            for name, v in pred.items():
                if name == "state":
                    continue
                copy = p.copy()
                copy[ix[ok]] = expit(logit(p[ix[ok]]) + 0.5 * (logit(v[ok]) - logit(pred["state"][ok])))
                test[name] = copy
            for row in report(dev, split, test, contrasts):
                rows.append(dict(task="all", pool="core", **row))
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reticlevalue.csv", index=False)
    print(df.query("pool=='both' or (task=='all' and ref=='state')").iloc[:, :9].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
