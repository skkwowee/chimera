"""Spectator opening forecast while all ten still have 100 HP.
Count too-fast encounters as negatives, never drop them from evaluation.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gaprace16 import design
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit


def main():
    d, h, _, _ = development()
    r, models, tick = design(h)
    full = (h[r, -1, :, 5] == 100).all(1)
    x = {key: models[key].reshape(len(r), 2, -1)[full, 0] for key in ("state", "forward", "reverse")}
    r = r[full]
    first = tick[full].min(1)
    hit = first <= 192
    timely = hit & (first >= 32)
    test = r < len(load_forecasts()[0])
    frame = d.iloc[r[test]].reset_index(drop=True)
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    total = np.unique(rd).size
    target = timely[test]
    delay = first[test]
    shot = np.load(OUT / "nextfire-local.npy")[r[test]]
    shot = np.where(shot > 0, shot, 193).min(1)
    group = pd.factorize(frame.series)[0]
    n = group.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for key, features in x.items():
                for suffix, y in (("any", hit), ("early", timely)):
                    p = pred.setdefault(key + "_" + suffix, np.full(len(r), np.nan))
                    assert np.isnan(p[b]).all()
                    p[b] = fit(features, y, a, b)
        ref = (pred["state_early"][test] - target) ** 2
        for key, raw in pred.items():
            p = raw[test]
            assert np.isfinite(p).all()
            err = (p - target) ** 2
            gain = boot @ np.bincount(group, ref - err) / (boot @ np.bincount(group))
            for threshold in (0.2, 0.3, 0.4, 0.5):
                ix = choose(rd, frame.seconds.to_numpy(), p >= threshold)
                if not len(ix):
                    continue
                good = ix[target[ix]]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        threshold=threshold,
                        windows=len(p),
                        rounds=total,
                        base=target.mean(),
                        brier=err.mean(),
                        gain=(ref - err).mean(),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                        calls=len(ix),
                        coverage=len(ix) / total,
                        timely=len(good),
                        before_shot=((shot[good] >= 32) & (shot[good] <= delay[good])).sum(),
                        too_fast=(delay[ix] < 32).sum(),
                        no_hit=(delay[ix] > 192).sum(),
                        precision=target[ix].mean(),
                        score=p[ix].mean(),
                        lead_s=np.median(delay[good]) / 64 if len(good) else np.nan,
                    )
                )
        np.savez(OUT / f"gapopening-{split}-local.npz", r=r[test], **{k: p[test] for k, p in pred.items()})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapopening.csv", index=False)
    print(df.query("threshold==0.3").to_string(index=False))


if __name__ == "__main__":
    main()
