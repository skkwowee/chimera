"""Does binding individual movement to starting geometry help on development series?"""

import numpy as np
import pandas as pd
from features14 import OUT, development
from search14 import scoring, split, target
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(h, r):
    # Two-second displacement. Use only current survivors for comparable histories.
    n = len(h)
    start = h[:, -5]
    live = h[:, -1, :, 5] > 0
    assert (start[..., 5][live] > 0).all()
    pos = start[..., :3] / 1000
    v = (h[:, -1, :, :3] - start[..., :3]) / 500
    side = np.arange(10) // 5
    same = side[:, None] == side[None, :]
    delta = pos[:, None, :, :] - pos[:, :, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    unit = delta / distance[..., None].clip(min=0.01)
    spatial = []
    for group in (same & ~np.eye(10, dtype=bool), ~same):
        proximity = np.exp(-2 * distance) * group * live[:, None, :]
        mass = proximity.sum(2)
        bearing = (unit * proximity[..., None]).sum(2) / mass[..., None].clip(min=0.05)
        spatial.extend([mass, *bearing.transpose(2, 0, 1)])
    spatial.extend([r[:, -5, :, 0], r[:, -5, :, 2]])
    movement = [*v.transpose(2, 0, 1), np.linalg.norm(v, axis=-1), h[:, -4:, :, 10].mean(1), h[:, -4:, :, 11].mean(1)]
    a = np.stack(spatial, -1).reshape(n, 2, 5, -1)
    b = np.stack(movement, -1).reshape(n, 2, 5, -1)
    mask = live.reshape(n, 2, 5, 1)
    count = mask.sum(2)
    assert (count > 0).all()
    ma = (a * mask).sum(2) / count
    mb = (b * mask).sum(2) / count
    # E[a_i b_perm(i)] is product of side means for uniform permutations of live slots.
    aligned = np.einsum("nsia,nsib->nsab", a * mask, b) / count[..., None]
    independent = ma[..., None] * mb[..., None, :]

    def summarize(product):
        parts = []
        for i in (0, 4):
            direction = np.trace(product[:, :, i + 1 : i + 4, :3], axis1=-2, axis2=-1)
            parts.append(direction[..., None])
        parts.append(product[:, :, [0, 4, 8, 9], 3:].reshape(n, 2, -1))
        z = np.concatenate(parts, -1)
        return np.column_stack([z.reshape(n, -1), z[:, 0] - z[:, 1]])

    return np.column_stack([ma.reshape(n, -1), mb.reshape(n, -1)]), summarize(independent), summarize(aligned)


def main():
    d, h, r, y = development()
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    raw, average, aligned = features(h, r)
    with np.load(OUT / "local_features.npz") as f:
        base = np.column_stack(
            [f[k] for k in ["state", "phase", "economy", "route", "motion", "social", "prior", "activity"]] + [raw]
        )
    rows = []
    for task in ["direction", "endpoint", "win"]:
        truth = target(d, y, task)
        take = idx[truth[idx] >= 0]
        scores = {}
        for name, extra in [
            ("base", None),
            ("averaged", average),
            ("aligned", aligned),
            ("both", np.column_stack([average, aligned])),
        ]:
            x = base if extra is None else np.column_stack([base, extra])
            p = np.full((len(idx), 5 if task == "endpoint" else 2), np.nan)
            for fold in range(8):
                tr, te = split(d, fold)
                tr = tr[truth[tr] >= 0]
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500))
                model.fit(x[tr], truth[tr])
                p[te] = model.predict_proba(x[te])
            assert np.isfinite(p).all()
            scores[name] = scoring(d, truth, take, p[take])
        for name, s in scores.items():
            diff = scores["averaged"] - s
            rows.append(
                dict(
                    task=task,
                    model=name,
                    windows=len(take),
                    series=len(s),
                    brier=s.mean(),
                    gain_vs_average=diff.mean(),
                    better_than_average=int((diff > 0).sum()),
                )
            )
        print(rows[-2:], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "binding.csv", index=False)


if __name__ == "__main__":
    main()
