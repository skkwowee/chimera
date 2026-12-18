"""After a possible opening firearm hit, forecast both endpoints surviving two seconds."""

import numpy as np
import pandas as pd
from aimparts16 import match
from firstrike16 import I, J, design
from gunrace16 import outcomes
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from visionconvert16 import extra


def main(variants=None, profile="covervalue"):
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    valid, features = design(h)
    state = context(d, h)[0]
    mass = outcomes(valid, 192)[:, :100:2]
    r, e = np.where(mass)
    wt = mass[r, e]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, I[e], J[e], 0]
    assert ((gun > 0) & (gun <= 192)).all()
    when = np.load(OUT / "outcomes-local.npz")["when"]
    death = np.where(when > 0, when, 999)
    victim = death[r, J[e]] - gun
    attacker = death[r, I[e]] - gun
    assert (victim >= 0).all()
    label = 2 * np.select([victim == 0, victim <= 128], [0, 1], default=2) + (attacker <= 128)
    direct, support = extra(h)
    z = np.load(OUT / "covermotion-local.npy")[:, I, J]
    endpoint = np.stack([z[:, :, 0, 0], z[:, :, 1, 1]], 2)
    movement = np.linalg.norm(h[:, -1, :, :3] - h[:, -2, :, :3], axis=2) / 120
    base = np.dstack(
        [
            features["direct"],
            direct,
            endpoint,
            movement[:, I],
            movement[:, J],
            np.broadcast_to(state[:, None], (len(d), 50, state.shape[1])),
        ]
    )
    cross = np.stack([z[:, :, 0, 1], z[:, :, 1, 0]], 2)
    covered = z[:, :, 0, 0] & ~z[:, :, 1, 1]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    side = np.arange(10) // 5
    allies = (seen & (side[:, None] != side)).sum(1)[:, I] - seen[:, J, I]

    def expand(m):
        return np.dstack([m, m * covered[..., None], m * covered[..., None] * allies[..., None]])

    from social16 import peer_index

    peers = peer_index(h[:, -1, :, 5] > 0)
    order = peers[:, I] * 5 + peers[:, J] % 5
    np.testing.assert_array_equal(np.take_along_axis(valid, order, 1), valid)
    rotated = np.take_along_axis(support, order[..., None], 1)
    team = support.reshape(len(d), 2, 25, 8)
    ok = valid.reshape(len(d), 2, 25, 1)
    mean = (team * ok).sum(2) / ok.sum(2).clip(min=1)
    pooled = mean[:, I // 5]
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        pair = np.load(OUT / f"gunearly-{split}-local.npz")["hidden"][:, :100:2]
        old = np.load(OUT / f"firepool-{split}-local.npz")["joint"][:, :50].astype(float)
        margins = match(pair.reshape(n, 2, 5, 5), old.reshape(n, 2, 5, 5)).reshape(n, 50)
        value = np.full((n, 2, 6), np.nan)
        recipes = (
            ("direct", None),
            ("support", support),
            ("rotated", rotated),
            ("pooled", pooled),
            ("incoming", support[..., ::2]),
            ("outgoing", support[..., 1::2]),
            ("latest", support[..., [2, 3, 6, 7]]),
            ("cross", np.dstack([support, expand(cross)])),
            ("symmetric", np.dstack([support, expand(cross.mean(2, keepdims=True))])),
        )
        if variants is not None:
            recipes = variants(h, support)
        for mode, more in recipes:
            x = base if more is None else np.dstack([base, more])
            p = np.full((n, 50, 6), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                use = np.isin(r, tr)
                a, b = r[use], e[use]
                if mode == "direct":
                    group = 6 * (I[b] // 5) + label[use]
                    model = LogisticRegression(C=1, max_iter=400).fit(
                        np.column_stack([state[a], np.eye(12)[group]]), y[a], sample_weight=wt[use]
                    )
                    coef = model.coef_[0]
                    value[te] = expit(
                        (state[te] @ coef[:-12] + model.intercept_[0])[:, None, None] + coef[-12:].reshape(2, 6)
                    )
                model = LogisticRegression(C=0.25, max_iter=400).fit(x[a, b], label[use], sample_weight=wt[use])
                p[te] = model.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(-1, 50, 6)
            np.testing.assert_allclose(p.sum(2), 1)
            use = r < n
            actual = p[r[use], e[use]]
            loss = ((actual - np.eye(6)[label[use]]) ** 2).sum(1)
            survived = label[use] >= 4
            error = (actual[:, 4:].sum(1) - survived) ** 2
            v = (p * value[:, I // 5]).sum(2)
            if mode == "direct":
                ref = v
            np.savez(OUT / f"{profile}-{split}-{mode}-local.npz", change=pair * (v - ref), conditional=p)
            for key, q in (("actual", pair), ("matched", margins)):
                forecast = np.clip(pred + (q * (v - ref)).sum(1), 0, 1)
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        pair=key,
                        conditional=np.average(loss, weights=wt[use]),
                        survival=np.average(error, weights=wt[use]),
                        **score(forecast, y[:n], w),
                        **interval(dev, w, (pred - y[:n]) ** 2 - (forecast - y[:n]) ** 2),
                    )
                )
    df = pd.DataFrame(rows)
    print(
        df[["split", "mode", "pair", "conditional", "survival", "brier", "ece", "gain", "lower", "upper"]].to_string(
            index=False
        )
    )
    df.to_csv(OUT / f"{profile}.csv", index=False)


if __name__ == "__main__":
    main()
