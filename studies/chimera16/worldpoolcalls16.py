"""First high-confidence post-kill winner call per round. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, core
from worldpoolcal16 import main as run


def main():
    t = core()
    rows = []
    comparisons = []

    def calls(split, meta, g, eligible, delta, y, probabilities):
        tick = t["tick"] + delta
        seconds = (t["remaining"] - delta) / 64.0
        idx = np.flatnonzero(eligible)
        assert (seconds[idx] >= 0).all()
        seq = idx[np.argsort(tick[idx], kind="stable")]
        rounds = np.unique(g[seq])
        n = len(rounds)
        _, series = np.unique(meta.series.to_numpy()[rounds], return_inverse=True)
        m = series.max() + 1
        boot = np.random.default_rng(1633).multinomial(m, np.full(m, 1 / m), size=10000)
        denom = boot @ np.bincount(series)
        for rule, level in [
            ("threshold", 0.8),
            ("threshold", 0.9),
            ("threshold", 0.95),
            ("budget", 0.1),
            ("budget", 0.25),
            ("budget", 0.5),
        ]:
            outcomes = {}
            for name, p in probabilities.items():
                confidence = np.maximum(p, 1 - p)
                threshold = level
                if rule == "budget":
                    peaks = pd.Series(confidence[seq]).groupby(g[seq]).max().to_numpy()
                    threshold = np.sort(peaks)[-round(n * level)]
                selected = seq[confidence[seq] >= threshold]
                _, j = np.unique(g[selected], return_index=True)
                a = selected[j]
                if rule == "budget":
                    assert len(a) == round(n * level)
                assert len(a) > 0
                correct = (p[a] >= 0.5) == y[a]
                ids = np.searchsorted(rounds, g[a])
                outcomes[name] = np.zeros((n, 3))
                outcomes[name][ids] = np.c_[correct, ~correct, correct & (seconds[a] >= 10)]
                rows.append(
                    dict(
                        split=split,
                        rule=rule,
                        level=level,
                        model=name,
                        threshold=threshold,
                        rounds=n,
                        calls=len(a),
                        hits=correct.sum(),
                        errors=(~correct).sum(),
                        expected=confidence[a].sum(),
                        median_s=np.median(seconds[a]),
                        correct_10s=(correct & (seconds[a] >= 10)).sum(),
                        errors_10s=((~correct) & (seconds[a] >= 10)).sum(),
                        brier=np.mean((p[a] - y[a]) ** 2),
                    )
                )
            for key in ["plusHPPathRaw", "plusHPPathScale", "siteShrink", "plusHPDirectShrink"]:
                diff = outcomes["plusHPPathShrink"] - outcomes[key]
                for col, metric in enumerate(["hits", "errors", "correct_10s"]):
                    total = np.bincount(series, diff[:, col])
                    low, high = np.quantile((boot @ total) / denom, [0.025, 0.975])
                    comparisons.append(
                        dict(
                            split=split,
                            rule=rule,
                            level=level,
                            reference=key,
                            metric=metric,
                            difference=total.sum() / n,
                            low=low,
                            high=high,
                        )
                    )
        print(split, len(rounds), flush=True)

    run(groups=3, calls=calls)
    for data, suffix in [(rows, "alerts"), (comparisons, "paired")]:
        pd.DataFrame(data).to_csv(OUT / f"worldpoolcalls16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
