"""Nectar. Which quiet teammate will break silence first?

Exploratory ordering test on clocks with two or more candidates.
Combine separate actor distributions assuming independent times. In a
bin split first credit equally over players assigned to that earliest
bin. Integrate all such assignments exactly. Use random resolution of
actual same-tick ties in expectation in the Brier score. The late event
requires nobody eligible to have shot before one second. Evaluate one
first qualifying call per round in each list. Neither being first nor
shooting establishes a target, coordination or a causal advantage.
"""

from itertools import product

import numpy as np
import pandas as pd
from nectarscore16 import OUT, SPLITS, bootstrap, development, first, load, masks, read, targets, unpack


def integrate(a):
    # For each i and bin, the probability that all others fire later
    # or tie in the bin and i wins a uniformly selected tie. The
    # integral of x**k on [0,1] is 1/(k+1) for k other tied actors.
    # Three Gaussian points integrate through degree five exactly.
    p = np.zeros_like(a, dtype=float)
    later = (1 - a.cumsum(2)).clip(0, 1)
    grid, weight = np.polynomial.legendre.leggauss(3)
    for x, w in zip((grid + 1) / 2, weight / 2, strict=True):
        prob = later + x * a
        for k in range(5):
            p[:, k] += w * a[:, k] * np.prod(prob[:, np.arange(5) != k], axis=1)
    np.testing.assert_allclose(p.sum((1, 2)), 1 - later[:, :, -1].prod(1), atol=2.0e-6)
    return p


def verify():
    rng = np.random.default_rng(3)
    a = rng.dirichlet(np.ones(6), 5)
    exact = np.zeros((5, 5))
    for case in product(range(6), repeat=5):
        tick = min(case)
        if tick < 5:
            winners = np.array(case) == tick
            exact[winners, tick] += a[np.arange(5), case].prod() / winners.sum()
    np.testing.assert_allclose(exact, integrate(a[None, :, :5])[0], atol=1.0e-12)


def loss(q, y):
    v = q.reshape(len(q), -1)
    t = y.reshape(len(y), -1)
    rest = 1 - v.sum(1)
    return 1 + (v * v).sum(1) + rest**2 - 2 * ((v * t).sum(1) + rest * (1 - t.sum(1)))


def main():
    verify()
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        i, q, _ = read(z, s, "direct")
        mask = masks(z, t, i)["multiple"]
        use = np.flatnonzero(mask.any(1))
        j = i[use]
        slots = (1 - z["i"][j, None] // 5) * 5 + np.arange(5)
        valid = mask[use[:, None], slots]
        when = np.where(valid, t["first"][j[:, None], slots], 193)
        end = when.min(1)
        phase = t["phase"][j[:, None], slots]
        match = (when == end[:, None]) & (when < 193)
        named = match / match.sum(1, keepdims=True).clip(1)
        y = named[:, :, None] * (phase[:, :, None] == np.arange(5))
        pool = {}
        for key in ("direct", "chain") + (("quiet", "still", "peer", "swap", "wrong") if s == "strict" else ()):
            if key != "direct":
                same, q, _ = read(z, s, key)
                np.testing.assert_array_equal(i, same)
            clock = unpack(z, i, q)[0]
            a = clock[use[:, None], slots].astype(float) * valid[:, :, None]
            pool[key] = integrate(a)
        equal = valid / valid.sum(1, keepdims=True)
        for key in ("chain", "direct"):
            pool[key + "_equal"] = pool[key].sum(1, keepdims=True) * equal[:, :, None]
        r, at = z["r"][j], z["tick"][j]
        stat = bootstrap(d, r)
        for mode, k in (("full", slice(0, 5)), ("late", slice(3, 5)), ("early", slice(0, 3)), ("name", slice(0, 5))):

            def part(x, k=k, mode=mode):
                return x[:, :, k] if mode == "full" else x[:, :, k].sum(2)

            scores = {key: loss(part(a), part(y)) for key, a in pool.items()}
            for key, ref in [("chain", k0) for k0 in pool if k0 not in ("chain", "direct_equal")] + [
                ("direct", "direct_equal")
            ]:
                old = scores[ref]
                new = scores[key]
                rows.append(
                    dict(
                        split=s,
                        mode=mode,
                        model=key,
                        ref=ref,
                        n=len(j),
                        ties=(match.sum(1) > 1).sum(),
                        events=round(part(y).sum()),
                        pred=part(pool[key]).sum() / len(j),
                        base=old.mean(),
                        score=new.mean(),
                        **stat(old - new),
                    )
                )
            if s != "strict" or mode not in ("name", "late"):
                continue
            for key in ("direct", "chain"):
                a = part(pool[key])
                who = a.argmax(1)
                p = a.max(1)
                for cut in (0.55, 0.7) if mode == "name" else (0.2, 0.25):
                    ids = np.flatnonzero(p >= cut)
                    b = ids[first(r[ids], at[ids], p[ids])]
                    correct = part(y)[b, who[b]]
                    good = b[correct == 1]
                    rows.append(
                        dict(
                            split=s,
                            mode=mode + "_calls",
                            model=key,
                            ref="threshold",
                            n=len(b),
                            threshold=cut,
                            eligible=len(np.unique(r)),
                            pred=p[b].mean(),
                            unique=len(good),
                            missed=(correct == 0).sum(),
                            ties=((correct > 0) & (correct < 1)).sum(),
                            expected=correct.sum(),
                            lead=np.median(end[good]) / 64,
                            one=(end[good] >= 64).sum(),
                            **bootstrap(d, r[b])(correct),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "nectarrank.csv", index=False, float_format="%.10f")
    print(table.query('split=="strict" and ref=="threshold"').to_string(index=False))


if __name__ == "__main__":
    main()
