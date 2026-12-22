"""Roselite. Matched review budgets for the earliest miss per round.
Rank the archived development clips offline using predicted probability
of a named trade. Fixed counts refer to the entire review queue. There
is no online threshold claim. Compare two models on exactly the same
round universe. Percentile intervals resample series at fixed ranks.
"""

import numpy as np
import pandas as pd
from roselitetrade16 import FILE, development, m, read, scopes, targets


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    i = scopes(z)["first"]
    assert len(np.unique(z["r"][i])) == len(i)
    _, _, trade, who, lead, end, _ = targets(z)
    series, ids = np.unique(d.series.to_numpy()[z["r"][i]], return_inverse=True)
    w = np.random.default_rng(713).multinomial(len(series), np.full(len(series), 1 / len(series)), size=2000)
    rows = []
    for split in ("strict", "teams", "maps"):
        for count in (100, 250, 500, len(i)):
            baseline = None
            for model in ("direct", "wrong", "chain"):
                v = arms[split + "_" + model][i, 51:]
                score = v.max(1)
                order = np.argsort(-score, kind="stable")[:count]
                at = i[order]
                good = trade[at] & (v.argmax(1)[order] == who[at])
                chosen = at[good]
                n = w @ np.bincount(ids[order], minlength=len(series))
                hits = w @ np.bincount(ids[order[good]], minlength=len(series))
                rate = hits / n.clip(min=1)
                if baseline is None:
                    baseline = rate
                low, high = np.quantile(rate - baseline, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        budget=count,
                        eligible=len(i),
                        all_trades=trade[i].sum(),
                        trades=trade[at].sum(),
                        hits=good.sum(),
                        false=count - good.sum(),
                        observed=good.mean(),
                        forecast=score[order].mean(),
                        lower_vs_direct=low,
                        upper_vs_direct=high,
                        first_s=np.median(lead[chosen]) / 64,
                        reply_s=np.median(end[chosen]) / 64,
                        early=(lead[chosen] >= 16).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "roseliterank.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
