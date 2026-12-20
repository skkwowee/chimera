"""Spectator warning before a shot and subsequent opposing gun damage.
First call per round. No labels used for eligibility or alert selection.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gaprace16 import design
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, h, _, _ = development()
    r, models, tick = design(h)
    x = {key: models[key].reshape(len(r), 2, -1)[:, 0] for key in ("state", "forward", "reverse")}
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r]
    assert not fire[:, -1].any()
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1, 0]

    def recent(v):
        return np.log1p(v.reshape(len(r), -1, 2, 5).sum(3)).reshape(len(r), -1)

    extended = np.c_[x["forward"], recent(fire[:, :-1]), recent(steps)]
    shot = np.load(OUT / "nextfire-local.npy")[r]
    shot = np.where(shot > 0, shot, 193).min(1)
    delay = tick.min(1)
    hit = delay <= 192
    timely = hit & (shot >= 32) & (shot <= delay)
    classes = np.select([timely, hit, shot <= 192], [1, 2, 3], default=0)
    test = r < len(load_forecasts()[0])
    frame = d.iloc[r[test]].reset_index(drop=True)
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    target = timely[test]
    group = pd.factorize(frame.series)[0]
    n = group.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    assert test.sum() == 8854 and len(np.unique(rd)) == 772
    rows = []
    for split in ("teams", "maps"):
        pred = {
            key: np.full(len(r), np.nan)
            for key in [*x, "history", "competing", "damage", "multi_state", "multi_forward", "multi_reverse"]
        }
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            assert np.isnan(pred["state"][b]).all()
            for key, features in {**x, "history": extended}.items():
                pred[key][b] = fit(features, timely, a, b)
            pred["damage"][b] = fit(x["forward"], hit, a, b)
            for key, features in {"competing": extended, **{"multi_" + k: v for k, v in x.items()}}.items():
                scale = StandardScaler().fit(features[a])
                m = LogisticRegression(C=0.01, max_iter=500).fit(scale.transform(features[a]), classes[a])
                assert m.n_iter_.max() < 500 and m.classes_[1] == 1
                pred[key][b] = m.predict_proba(scale.transform(features[b]))[:, 1]
        np.savez(OUT / f"gapwarning-{split}-local.npz", r=r[test], **{k: p[test] for k, p in pred.items()})
        ref = (pred["state"][test] - target) ** 2
        for key, raw in pred.items():
            p = raw[test]
            assert np.isfinite(p).all()
            err = (p - target) ** 2
            gain = boot @ np.bincount(group, ref - err) / (boot @ np.bincount(group))
            extra = (pred["multi_state"][test] - target) ** 2 - err
            diff = boot @ np.bincount(group, extra) / (boot @ np.bincount(group))
            for level in (0.15, 0.2, 0.3, 0.4):
                ix = choose(rd, frame.seconds.to_numpy(), p >= level)
                if not len(ix):
                    continue
                good = ix[target[ix]]
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        level=level,
                        windows=len(p),
                        base=target.mean(),
                        brier=err.mean(),
                        gain=(ref - err).mean(),
                        vs_multi_state=extra.mean(),
                        extra_low=np.quantile(diff, 0.025),
                        extra_high=np.quantile(diff, 0.975),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                        calls=len(ix),
                        coverage=len(ix) / 772,
                        timely=len(good),
                        untimely_hit=(classes[test][ix] == 2).sum(),
                        shot_only=(classes[test][ix] == 3).sum(),
                        quiet=(classes[test][ix] == 0).sum(),
                        precision=target[ix].mean(),
                        score=p[ix].mean(),
                        shot_s=np.median(shot[test][good]) / 64 if len(good) else np.nan,
                        damage_s=np.median(delay[test][good]) / 64 if len(good) else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    assert (df.calls == df.timely + df.untimely_hit + df.shot_only + df.quiet).all()
    df.to_csv(OUT / "gapwarning.csv", index=False)
    print(df.query("level==0.2").to_string(index=False))


if __name__ == "__main__":
    main()
