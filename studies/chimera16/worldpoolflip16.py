"""Close-round disagreement and direction of probability changes. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, core
from worldpoolcal16 import main as run


def main():
    t = core()
    rows = []

    def margins(split, meta, g, eligible, delta, y, probabilities, net):
        tick = t["tick"] + delta
        lead = (t["remaining"] - delta) / 64
        path = probabilities["plusHPPathShrink"]
        for scope, mask in [("close", abs(net) <= 1), ("even", net == 0), ("one", abs(net) == 1)]:
            ids = np.flatnonzero(eligible & mask)
            seq = ids[np.argsort(tick[ids], kind="stable")]
            rounds = np.unique(g[ids])
            _, series = np.unique(meta.series.to_numpy()[rounds], return_inverse=True)
            m = series.max() + 1
            boot = np.random.default_rng(1634).multinomial(m, np.full(m, 1 / m), size=10000)
            for ref in ["health", "plusHPDirect", "site", "count"]:
                other = probabilities[ref + "Shrink"]
                gap = np.abs(path - other)
                flip = (path >= 0.5) != (other >= 0.5)
                for rule, use in [
                    ("first", eligible),
                    ("flip", flip),
                    ("flip60", flip & (np.maximum(path, 1 - path) >= 0.6)),
                    ("shift05", gap >= 0.05),
                    ("shift10", gap >= 0.1),
                    ("shift15", gap >= 0.15),
                ]:
                    cand = seq[use[seq]]
                    _, j = np.unique(g[cand], return_index=True)
                    a = cand[j]
                    if not len(a):
                        continue
                    assert (lead[a] >= 0).all()
                    chosen = series[np.searchsorted(rounds, g[a])]
                    sizes = np.bincount(chosen, minlength=m)
                    den = boot @ sizes
                    valid = den > 0
                    truth = y[a]
                    p = path[a]
                    q = other[a]
                    right = (p >= 0.5) == truth
                    baseline = (q >= 0.5) == truth
                    raised = p > q
                    p_up = np.where(raised, p, 1 - p)
                    q_up = np.where(raised, q, 1 - q)
                    won = raised == truth

                    def interval(z, chosen=chosen, m=m, boot=boot, valid=valid, den=den):
                        value = boot @ np.bincount(chosen, weights=z, minlength=m)
                        return np.quantile(value[valid] / den[valid], [0.025, 0.975])

                    diff = (p - truth) ** 2 - (q - truth) ** 2
                    low, high = interval(diff)
                    lo, hi = interval(right.astype(float) - baseline)
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            reference=ref,
                            rule=rule,
                            rounds=len(rounds),
                            calls=len(a),
                            series=(sizes > 0).sum(),
                            hits=right.sum(),
                            errors=(~right).sum(),
                            expected=np.maximum(p, 1 - p).sum(),
                            ref_hits=baseline.sum(),
                            rescued=(right & ~baseline).sum(),
                            lost=(~right & baseline).sum(),
                            median_s=np.median(lead[a]),
                            correct_10s=(right & (lead[a] >= 10)).sum(),
                            raised_win=won.mean(),
                            raised_path=p_up.mean(),
                            raised_ref=q_up.mean(),
                            brier=np.mean((p - truth) ** 2),
                            ref_brier=np.mean((q - truth) ** 2),
                            difference=diff.mean(),
                            low=low,
                            high=high,
                            accuracy_low=lo,
                            accuracy_high=hi,
                        )
                    )

    run(groups=3, margins=margins, margin_prefix="worldpoolflip16")
    pd.DataFrame(rows).to_csv(OUT / "worldpoolflip16_calls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
