"""How often is the first firearm damage between the allocated players?

Conditional scoring of frozen development forecasts on equal hit snapshots.
Normalized any-hit weights are a proxy for first-pair probability. No
recalibration. The target is undirected. Average over tied first pairs and
random ordering of exact ties in predicted ranks. Natural logarithms.
Series bootstrap uses fixed predictions. Hidden means no live pair with
potential sight in either direction at the cutoff, not actual perception.
"""

import numpy as np
import pandas as pd
from gapallocation16 import pairing
from history16 import OUT, development, load_forecasts


def scores(q, target):
    rr, cc = np.where(target > 0)
    prob = q[rr, cc]
    assert (prob > 0).all()
    higher = (q[rr] > prob[:, None]).sum(1)
    same = (q[rr] == prob[:, None]).sum(1)

    def reduce(x):
        return np.bincount(rr, weights=x * target[rr, cc], minlength=len(q))

    def top(k):
        return reduce(((k - higher) / same).clip(0, 1))

    return dict(top1=top(1), top3=top(3), logloss=reduce(-np.log(prob)))


def main():
    d = load_forecasts()[0]
    n = len(d)
    live = development()[1][:n, -1, :, 5] > 0
    multi = live.reshape(n, 2, 5).sum(2).min(1) >= 2
    eligible = live[:, :5, None] & live[:, None, 5:]
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    hidden = ~((view[:, :5, 5:] | view[:, 5:, :5].transpose(0, 2, 1)) & eligible).any((1, 2))
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :, :, 0]
    clock = np.where(gun > 0, gun, 999)
    tick = clock.min((1, 2))
    hit = tick <= 192
    directed = (clock == tick[:, None, None]) & hit[:, None, None]
    first = directed[:, :5, 5:] | directed[:, 5:, :5].transpose(0, 2, 1)
    assert not (first & ~eligible).any()
    count = first.sum((1, 2))
    np.testing.assert_array_equal(count > 0, hit)
    target = first.reshape(n, 25) / count.clip(min=1)[:, None]
    series = pd.factorize(d.series)[0]
    m = series.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=10000)
    output = []
    for split in ("teams", "maps"):
        r, i, j, _, options = pairing(split)
        for a, b in zip((r, i, j), np.where(eligible), strict=True):
            np.testing.assert_array_equal(a, b)
        results = {}
        for name, v in options.items():
            q = np.zeros((n, 25))
            q[r, i * 5 + j] = v
            np.testing.assert_allclose(q.sum(1), 1)
            results[name] = scores(q, target)
        np.testing.assert_allclose(results["uniform"]["top1"][hit], 1 / np.bincount(r)[hit])
        for scope, mask in dict(
            all=hit,
            unique=count == 1,
            multi=multi,
            multi_hidden=multi & hidden,
            multi_hidden_late=multi & hidden & (tick >= 64),
            multi_visible=multi & ~hidden,
        ).items():
            ok = hit & mask
            g = series[ok]
            den = boot @ np.bincount(g, minlength=m)
            for task, matched in results["matched"].items():
                for name, metrics in results.items():
                    score = metrics[task]
                    change = (matched[ok] - score[ok]) * (-1 if task == "logloss" else 1)
                    total = np.bincount(g, change, minlength=m)
                    low, high = np.quantile((boot @ total) / den, [0.025, 0.975])
                    output.append(
                        dict(
                            split=split,
                            scope=scope,
                            n=ok.sum(),
                            series=len(np.unique(g)),
                            multi_pair_ties=(count[ok] > 1).sum(),
                            reciprocal_ties=(directed[ok].sum((1, 2)) > count[ok]).sum(),
                            median_seconds=np.median(tick[ok]) / 64,
                            metric=task,
                            model=name,
                            score=score[ok].mean(),
                            matched_gain=change.mean(),
                            low=low,
                            high=high,
                            improved=(total > 0).sum(),
                        )
                    )
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gapallocevent.csv", index=False)
    print(out.query("scope in ('all','multi_hidden') and model!='matched'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
