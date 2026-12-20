"""First spectator call per eligible development round for enemy firearm damage
to one hidden player within 64 ticks. At the first sampled crossing, choose
the highest score with ties by slot. Keep short rounds. Later hits are misses.
Coverage reports open-path eligible rounds and the parent preplant population.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    stop = round_limits(d)
    ticks = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[..., 0]
    parent = np.load(OUT / "forkpath-local.npz")["source"][: len(d)] > 0
    rounds = len(np.unique(rd[parent]))
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"pressurearc-{split}-local.npz")
        r, j = cache["r"], cache["j"]
        assert parent[r].all() and len(np.unique(10 * r + j)) == len(r)
        g = rd[r]
        t = ticks[r, j]
        assert (t <= stop[r]).all()
        y = (t > 0) & (t <= 64)
        eligible = len(np.unique(g))
        positives = len(np.unique(g[y]))
        for model in ("path", "sums"):
            p = cache[model]
            assert ((p >= 0) & (p <= 1)).all()
            order = np.lexsort((j, -p, sec[r], g))
            for threshold in (0.2, 0.35, 0.5):
                cross = order[p[order] >= threshold]
                a = cross[np.unique(g[cross], return_index=True)[1]]
                count = len(a)
                truth = y[a]
                hit = a[truth]
                score = p[a]
                lead = t[hit]
                bins = np.minimum((score * 10).astype(int), 9)
                ece = np.abs(np.bincount(bins, weights=score - truth, minlength=10)).sum()
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        threshold=threshold,
                        parent_rounds=rounds,
                        eligible=eligible,
                        positive_rounds=positives,
                        events=y.sum(),
                        calls=count,
                        coverage=count / eligible,
                        parent_coverage=count / rounds,
                        hits=len(hit),
                        false_alarms=(~truth).sum(),
                        late_65_128=(t[a] > 64).sum(),
                        short_round=(stop[r[a]] < 64).sum(),
                        round_recall=len(hit) / positives,
                        precision=truth.mean() if count else np.nan,
                        mean=score.mean() if count else np.nan,
                        bias=(score - truth).mean() if count else np.nan,
                        ece10=ece / count if count else np.nan,
                        brier=((score - truth) ** 2).mean() if count else np.nan,
                        median_lead_s=np.median(lead) / 64 if len(hit) else np.nan,
                        lead32=(lead >= 32).sum(),
                        lead16=(lead >= 16).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    assert (out.calls == out.hits + out.false_alarms).all()
    out.to_csv(OUT / "pressurecalls.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
