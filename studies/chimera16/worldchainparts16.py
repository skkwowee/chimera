"""Where does the two-return log score improve? Development spectator analysis."""

import numpy as np
import pandas as pd
from worldreturnchain16 import OUT, main, study


def evaluate(rows, split, fold, models, ids, sample, r, idx, a, b, target, delay):
    n = len(target)
    row = np.arange(n)
    hit = target < 16
    true = r[(target[r] == idx)]
    np.testing.assert_array_equal(true, row[hit])
    which = a[target[r] == idx]
    mass = np.bincount(ids)

    def bounds(v, mask):
        sums = np.bincount(ids, weights=v * mask, minlength=len(mass))
        count = np.bincount(ids, weights=mask, minlength=len(mass))
        return np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])

    def factors(p):
        q = p[:, :16].sum(1)
        cond = p[:, :16] / np.where(q > 0, q, 1)[:, None]
        return q, cond

    def combine(q, cond):
        result = np.c_[q[:, None] * cond, 1 - q]
        np.testing.assert_allclose(result.sum(1), 1)
        return result

    direct, _ = factors(models["direct"])
    staged, pair = factors(models["staged"])
    models["hybrid"] = combine(direct, pair)
    # Fixed temperature sensitivity test, no tuning on outer labels.
    soft = pair**0.8
    soft /= np.where(staged > 0, soft.sum(1), 1)[:, None]
    models["soft"] = combine(staged, soft)
    np.testing.assert_array_equal(soft.argmax(1), pair.argmax(1))
    multi = np.bincount(r, minlength=n) > 1
    ref = {}
    for name, p in models.items():
        q, cond = factors(p)
        first = np.zeros((n, 10))
        np.add.at(first, (r, a), cond[r, idx])
        ll = -np.log(p[row, target])
        binary = -np.log(np.where(hit, q, 1 - q))
        actor = np.zeros(n)
        actor[hit] = -np.log(cond[true, target[hit]])
        one = np.zeros(n)
        one[hit] = -np.log(first[true, which])
        two = actor - one
        assert two.min() > -1e-9
        np.testing.assert_allclose(ll, binary + actor, atol=1e-12)
        pick = cond.argmax(1)
        prob = p[row, pick]
        calls = []
        for f in np.unique(fold):
            pool = row[fold == f]
            calls.extend(pool[np.argsort(-prob[pool], kind="stable")[: round(len(pool) * 0.1)]])
        c = np.asarray(calls)
        correct = pick == target
        for part, loss, mask in [
            ("joint", ll, row >= 0),
            ("occurrence", binary, row >= 0),
            ("identity", actor, hit),
            ("choice", actor, hit & multi),
            ("first", one, hit),
            ("second", two, hit),
        ]:
            if name == "direct":
                ref[part] = loss
            diff = loss - ref[part]
            low, high = bounds(diff, mask)
            rows.append(
                dict(
                    split=split,
                    model=name,
                    part=part,
                    n=mask.sum(),
                    loss=loss[mask].mean(),
                    delta=diff[mask].mean(),
                    low=low,
                    high=high,
                    chain_brier=np.mean((q - hit) ** 2),
                    pair_correct=correct[hit].sum(),
                    choice_correct=correct[hit & multi].sum(),
                    calls=len(c),
                    expected=prob[c].sum(),
                    correct=correct[c].sum(),
                    half=(correct[c] & (delay[c] >= 32)).sum(),
                    expected_events=q[c].sum(),
                    events=hit[c].sum(),
                )
            )
    print(split, flush=True)


def run(*args):
    rows = study(*args, extension=evaluate)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "worldchainparts16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=run)
