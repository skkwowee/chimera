"""Measure persistence of individual outcomes conditional on the same team and time."""

import numpy as np
import pandas as pd
from proxy15 import build
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, truth, _ = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    idx, _, full, eligible = build(d, h, r, y)
    i = np.flatnonzero((full & (idx >= 0))[: len(dev)])
    i = i[full[idx[i]]]
    j = idx[i]
    k = idx[j]
    assert (j < len(dev)).all() and (k < len(dev)).all()
    linked = k >= 0
    print(
        "full to full, linked, proxy, linked proxy", len(i), linked.sum(), eligible[i].sum(), eligible[i[linked]].sum()
    )
    i, j, k = i[linked], j[linked], k[linked]
    hp = h[: len(dev), -1, :, 5].astype(float).reshape(-1, 2, 5)
    loss = hp[i] - hp[j]
    assert (loss >= 0).all() and (hp[j] > 0).all()
    a, b = np.triu_indices(5, 1)
    diff = loss[:, :, a] - loss[:, :, b]
    gap = np.abs(hp[j][:, :, a] - hp[j][:, :, b])
    assert gap.shape == diff.shape
    healthier = (hp[j][:, :, a] - hp[j][:, :, b]) * np.sign(diff) > 0
    rows = []
    for endpoint, out in [("any_loss", hp[k] < hp[j]), ("inactive", hp[k] == 0)]:
        result = (out[:, :, a].astype(float) - out[:, :, b]) * np.sign(diff)
        for name, keep in [
            ("all", np.ones_like(diff, bool)),
            ("within_10", gap <= 10),
            ("healthier", healthier),
            ("exact", gap == 0),
        ]:
            valid = keep & (diff != 0)
            count = valid.sum((1, 2))
            use = count > 0
            if not use.any():
                continue
            frame = dev.iloc[j[use]]
            w = weights(frame)
            per = (valid * result).sum((1, 2))[use] / count[use]
            by = pd.Series(w * per).groupby(frame.series.to_numpy()).sum().to_numpy()
            ci = np.random.default_rng(1515).choice(by, (20000, len(by))).sum(1)
            rows.append(
                dict(
                    endpoint=endpoint,
                    matching=name,
                    windows=len(frame),
                    series=len(by),
                    pairs=valid.sum(),
                    discordant=(valid & (result != 0)).sum(),
                    difference=w @ per,
                    lower=np.quantile(ci, 0.025),
                    upper=np.quantile(ci, 0.975),
                )
            )
    tab = pd.DataFrame(rows)
    print(tab.round(5).to_string(index=False))
    tab.to_csv(DEST / "carryover.csv", index=False)


if __name__ == "__main__":
    main()
