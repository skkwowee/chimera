"""Predict the last half-second of 3D motion from information at its start."""

import numpy as np
import pandas as pd
from draft16 import step
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import Ridge
from tenmask16 import first_visits

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    ix = first_visits(dev, h)
    frame = dev.iloc[ix]
    w = weights(frame)
    common, (near, second), target, _ = step(h, 16)
    eligible = (h[:, -1, :, 5] > 0).all(1)
    assert eligible[ix].all()
    # Perturb the response endpoint. No predictor may change.
    sample = h[ix[:80]].copy()
    sample[:, -1] = 0
    check, source, _, _ = step(sample, 16)
    for x, a in zip((common, near, second), (check, *source), strict=True):
        np.testing.assert_array_equal(x[ix[:80]], a)
    designs = dict(
        context=common,
        near=np.dstack([common, near]),
        second=np.dstack([common, second]),
        ally=np.dstack([common, near[:, :, :3]]),
        enemy=np.dstack([common, near[:, :, 3:]]),
    )
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full((len(ix), 10, 3), np.nan) for k in designs}
        for _, _, tr, te in folds(d, split == "maps"):
            a = tr[eligible[tr]]
            b = te[np.isin(te, ix)]
            if not len(b):
                continue
            for k, x in designs.items():
                model = Ridge(alpha=20).fit(x[a].reshape(-1, x.shape[-1]), target[a].reshape(-1, 3))
                pred[k][np.searchsorted(ix, b)] = model.predict(x[b].reshape(-1, x.shape[-1])).reshape(-1, 10, 3)
        error = {k: np.linalg.norm((v - target[ix]) * 120, axis=2).mean(1) for k, v in pred.items()}
        for control, key in [("context", "near"), ("second", "near"), ("context", "ally"), ("context", "enemy")]:
            rows.append(
                dict(
                    split=split,
                    control=control,
                    recipe=key,
                    n=len(ix),
                    reference=w @ error[control],
                    distance=w @ error[key],
                    **interval(frame, w, error[control] - error[key]),
                )
            )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.distance, t.gain, atol=1e-10)
    print(t.round(6).to_string(index=False))
    t.to_csv(OUT / "draftmotion.csv", index=False)


if __name__ == "__main__":
    main()
