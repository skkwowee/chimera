"""Does projecting an early or late damage advantage improve round forecasts?
Fixed 0.1 scale from gapshift16. Tied first hits have no directional value.
"""

import numpy as np
import pandas as pd
from gaprace16 import design
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    w = weights(dev)
    y = dev.win.to_numpy()
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    r, models, tick = design(h)
    shot = np.load(OUT / "nextfire-local.npy")[r]
    shot = np.where(shot > 0, shot, 193).min(1)
    first = tick.min(1)
    early = (shot >= 32) & (shot <= first)
    unique = tick[:, 0] != tick[:, 1]
    # classes 1/2 timely T/CT, 3/4 short notice T/CT, 5 other gunfire
    cls = np.where(unique, 1 + tick.argmin(1) + 2 * (~early), 5 * (shot <= 192))
    test = r < len(dev)
    ix = r[test]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        pred = {key: np.full((len(r), 6), np.nan) for key in ("state", "forward", "reverse")}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for key, p in pred.items():
                x = models[key].reshape(len(r), 2, -1)[:, 0]
                scale = StandardScaler().fit(x[a])
                m = LogisticRegression(C=0.01, max_iter=500).fit(scale.transform(x[a]), cls[a])
                np.testing.assert_array_equal(m.classes_, np.arange(6))
                assert m.n_iter_.max() < 500 and np.isnan(p[b]).all()
                p[b] = m.predict_proba(scale.transform(x[b]))
        for key in ("forward", "reverse"):
            delta = pred[key][test] - pred["state"][test]
            assert np.isfinite(delta).all()
            long = delta[:, 1] - delta[:, 2]
            short = delta[:, 3] - delta[:, 4]
            for channel, shift in dict(timely=long, short=short, both=long + short).items():
                top = np.argsort(-abs(shift))[: int(np.ceil(0.01 * len(ix)))]
                for scope, mask in dict(all=ix >= 0, other_rounds=~np.isin(rd[ix], rd[ix[top]])).items():
                    p = ref.copy()
                    p[ix[mask]] = (p[ix[mask]] + 0.1 * shift[mask]).clip(0, 1)
                    gain = (ref - y) ** 2 - (p - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            model=key,
                            channel=channel,
                            scope=scope,
                            changed=mask.sum(),
                            brier=w @ ((p - y) ** 2),
                            **interval(dev, w, gain),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapadvantage.csv", index=False)
    print(df.query("model=='forward'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
