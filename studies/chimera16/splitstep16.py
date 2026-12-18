"""Do recent steps predict a specific defender's death beyond approach and projected exposure?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index
from splitdanger16 import design
from splitpaths16 import features


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, ct, _, sole, j, quiet, fields = design(d, h)
    live = h[ix, -1, :, 5] > 0
    xy = h[ix, -5:, :, :3]
    dist = np.linalg.norm(xy[:, :, :5, None] - xy[:, :, None, 5:], axis=-1)
    pace = np.linalg.norm(xy[:, -1, :5] - xy[:, -3, :5], axis=-1) / 250
    near = np.exp(-dist[:, -1] / 700) * live[:, :5, None]
    approach = ((dist[:, -3] - dist[:, -1]) / 250).clip(-2, 2)
    z = np.load(OUT / "demosound-local.npz")["events"][ix, -4:, :5, 1]
    lag = z[..., 1, None, None] / 32
    pos = xy[:, :-1, None, 5:] * lag + xy[:, 1:, None, 5:] * (1 - lag)
    step = (
        (z[..., 0, None] > 0)
        & (np.linalg.norm(pos - z[..., None, 3:], axis=-1) <= z[..., 2, None])
        & live[:, None, :5, None]
    )
    r = np.arange(len(ix))[:, None, None]
    peer = peer_index(live)

    def agg(v):
        return np.dstack([v.sum(1), v.max(1), (v * near).max(1), (v * approach * near).sum(1)])

    base = np.dstack(
        [fields["forward"], features(ix)["joint"], agg(near), agg(near * pace[:, :, None]), agg(near * approach)]
    )
    now = step[:, -2:].any(1)
    cues = dict(
        recent=now,
        early=step[:, :2].any(1),
        source=now[r, peer[:, :5, None], np.arange(5)],
        listener=now[r, np.arange(5)[:, None], peer[:, None, 5:] - 5],
    )
    models = dict(base=base, **{k: np.dstack([base, agg(v)]) for k, v in cues.items()})
    ticks = np.load(OUT / "outcomes-local.npz")["when"][ix, 5:]
    death = (ticks > 0) & (ticks <= 192)
    use = np.flatnonzero(sole & (ix < len(dev)) & quiet[np.arange(len(ix)), j])
    assert len(use) == 2166 and now[use, :, j[use]].any(1).sum() == 381
    y = death[use, j[use]].astype(float)
    f = dev.iloc[ix[use]]
    w = weights(f)
    rows = []
    for split in ("maps", "teams"):
        pred = {k: np.full(len(use), np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            a, i = np.where(np.isin(ix, tr)[:, None] & ct)
            b = np.flatnonzero(np.isin(ix[use], te))
            if not len(b):
                continue
            for key, x in models.items():
                reg = LogisticRegression(C=0.15, max_iter=400).fit(x[a, i], death[a, i])
                pred[key][b] = reg.predict_proba(x[use[b], j[use[b]]])[:, 1]
        old = np.load(OUT / f"splitdanger-{split}-local.npz")
        np.testing.assert_array_equal(ix[sole & (ix < len(dev))], old["ix"])
        pred["first"] = old["first"][np.isin(old["ix"], ix[use])]
        v = pred.pop("recent")
        assert np.isfinite(v).all()
        for k, u in pred.items():
            loss = (u - y) ** 2
            new = (v - y) ** 2
            rows.append(
                dict(
                    split=split,
                    control=k,
                    baseline=w @ loss,
                    brier=w @ new,
                    ece=score(v, y, w)["ece"],
                    **interval(f, w, loss - new),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "splitstep.csv", index=False)


if __name__ == "__main__":
    main()
