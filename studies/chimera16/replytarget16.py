"""Conditional victim choice given the first killer within three seconds.

Fit over living opponents. In each narrower exposure set report coverage
before conditioning on the observed victim being inside that set.
Projected rays are geometric possibilities only, not actual vision.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from replyedge16 import I, J, labels
from scipy.optimize import minimize
from scipy.special import softmax
from social16 import peer_index


def fit(z, y, valid, tr, te):
    x = z[tr].astype(float)
    target = y[tr]
    mask = valid[tr]

    def objective(beta):
        p = softmax(np.where(mask, x @ beta, -1e6), axis=1)
        loss = -np.log(p[target].clip(min=1e-30)).sum() + 2 * beta @ beta
        return loss, np.einsum("ij,ijk->k", p - target, x) + 4 * beta

    result = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B")
    assert result.success, result.message
    return z[te] @ result.x


def design(h, *, all_pairs=False):
    state = h[:, -1]
    live = state[..., 5] > 0
    first, _ = labels(live)
    if all_pairs:
        ix, shooter = np.where(live)
        e = shooter * 5
    else:
        ix, e = np.where(first[:, :50])
    r = ix[:, None]
    k = I[e, None]
    j = 5 * (J[e, None] // 5) + np.arange(5)
    y = first[r, k * 5 + j % 5]
    valid = live[r, j]
    assert valid[y].all()
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"][:, -1]
    now = seen[r, k, j]
    ray = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, k, j].any(-1) & valid
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r, k * 5 + j % 5, :, :2].mean((-1, -2))
    angle = degrees(state)
    a = np.exp(-angle[r, k, j] / 12)
    b = np.exp(-angle[r, j, k] / 12)
    offset = state[r, j, :3] - state[r, k, :3]
    dist = np.linalg.norm(offset, axis=2)
    near = np.exp(-dist / 700)
    static = np.dstack(
        [
            near,
            dist / 1800,
            a,
            b,
            now,
            seen[r, j, k],
            a * now,
            ray,
            view["smoke"][r, -1, k, j],
            state[r, j, 5] / 100,
            state[r, j, 7] / 5000,
            offset[..., 2] / 500,
        ]
    )
    move = state[..., :2] - h[:, -2, :, :2]
    axis = offset[..., :2] / np.linalg.norm(offset[..., :2], axis=2, keepdims=True).clip(min=1)
    speed = np.linalg.norm(move[r, j], axis=2) / 125
    approach = -(move[r, j] * axis).sum(2) / 125
    closing = (move[r, k] * axis).sum(2) / 125
    kind, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, j]
    fire = np.load(OUT / "fireclock-local.npz")["counts"].sum(1)[r, j] > 0
    role = np.dstack(
        [
            ready,
            kind == 2,
            kind == 4,
            reload == 1,
            fire,
            inv[..., 0],
            inv[..., 10],
            b * ready,
            view["flash"][r, -1, j] > 0,
            seen.sum(1)[r, j] - now,
        ]
    )
    motion = np.dstack([speed, approach, closing, abs(approach)])
    forward = np.dstack([motion, grid[:, :, 0], a[..., None] * grid[:, :, 0]])
    reverse = np.dstack([motion, grid[:, :, 1], a[..., None] * grid[:, :, 1]])
    peer = peer_index(live)[r, j] % 5

    def rotate(z):
        return np.take_along_axis(z, peer[..., None], axis=1)

    fields = dict(
        static=static,
        move=np.dstack([static, forward]),
        action=np.dstack([static, role]),
        full=np.dstack([static, forward, role]),
        reverse=np.dstack([static, reverse, role]),
        swap_action=np.dstack([static, forward, rotate(role)]),
        swap_motion=np.dstack([static, rotate(forward), role]),
    )
    return (
        ix,
        y,
        fields,
        dict(live=valid, visible=valid & now, ray=ray, projected=valid & (now | (grid[:, :, 0].max(2) > 0))),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix, y, fields, masks = design(h)
    valid = masks["live"]
    sel = ix < n
    rows = []
    for split in ("teams", "maps"):
        scores = {k: np.full(y.shape, np.nan) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(ix, tr) & (valid.sum(1) > 1)
            test = np.isin(ix, te)
            if not test.any():
                continue
            for key, z in fields.items():
                scores[key][test] = fit(z, y, valid, train, test)
        for scope, mask in masks.items():
            multi = sel & (mask.sum(1) >= 2)
            keep = multi & (mask & y).any(1)
            if not keep.any():
                print("no cases", scope, multi.sum())
                continue
            series = d.series.to_numpy()[ix[keep]]
            group = np.unique(series, return_inverse=True)[1]
            g = group.max() + 1
            draw = np.random.default_rng(1515).integers(0, g, (20000, g))
            mass = np.bincount(group)[draw].sum(1)
            for key, z in scores.items():
                p = softmax(np.where(mask[keep], z[keep], -1e6), axis=1)
                brier = ((p - y[keep]) ** 2).sum(1)
                if key == "static":
                    baseline = brier
                if key == "full":
                    full = brier
                values = np.bincount(group, weights=baseline - brier)
                lo, hi = np.quantile(values[draw].sum(1) / mass, [0.025, 0.975])
                relative = np.full(3, np.nan)
                if key in ("reverse", "swap_action", "swap_motion"):
                    diff = np.bincount(group, weights=brier - full)
                    relative = np.r_[(brier - full).mean(), np.quantile(diff[draw].sum(1) / mass, [0.025, 0.975])]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        exposed=multi.sum(),
                        inside=keep.sum(),
                        series=len(set(series)),
                        chance=(1 / mask[keep].sum(1)).mean(),
                        top=(p.argmax(1) == y[keep].argmax(1)).mean(),
                        nll=-np.log(p[y[keep]]).mean(),
                        brier=brier.mean(),
                        gain=(baseline - brier).mean(),
                        lower=lo,
                        upper=hi,
                        full_gain=relative[0],
                        full_lo=relative[1],
                        full_hi=relative[2],
                        improved=(pd.Series(baseline - brier).groupby(series).mean() > 0).sum(),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "replytarget.csv", index=False)
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
