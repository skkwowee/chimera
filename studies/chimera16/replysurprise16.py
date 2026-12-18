"""Compare observed approach and turn to their expected values given earlier context."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression, Ridge
from social16 import peer_index


def design(d, h):
    before = h[:, -3]
    now = h[:, -1]
    active = before[:, :, 5] > 0
    side = np.arange(10) // 5
    peer = peer_index(now[:, :, 5] > 0)
    r = np.arange(len(h))[:, None]
    delta = before[:, None, :, :3] - before[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=3)
    known = np.load(OUT / "pastview-local.npz")["possible"][:, -5:-2].any(1)
    recent = np.load(OUT / "fireclock-local.npz")["counts"][:, :2].sum(1) > 0
    damage = (h[:, -5, :, 5] - before[:, :, 5]).clip(0, 100) / 100
    angle = degrees(before)
    old = h[:, -5]
    motion = (before[:, :, :3] - old[:, :, :3]) / 250
    response = (now[:, :, :3] - before[:, :, :3]) / 250
    shared = [
        before[:, :, 5] / 100,
        before[:, :, 7] / 5000,
        damage,
        recent,
        before[:, :, 13],
        np.linalg.norm(motion, axis=2),
        np.broadcast_to(side, active.shape),
        np.broadcast_to(d.seconds.to_numpy()[:, None] / 100, active.shape),
    ]
    outcomes = [np.linalg.norm(response, axis=2)]
    weights = []
    for same in (True, False):
        valid = active[:, None, :] & ~np.eye(10, dtype=bool) & ((side[:, None] == side) == same)
        target = np.where(valid, dist, np.inf).argmin(2)
        ok = valid.any(2)
        length = dist[r, np.arange(10), target]
        axis = delta[r, np.arange(10), target] / length[..., None].clip(min=1)
        view = known[r, np.arange(10), target] & ok
        rev = known[r, target, np.arange(10)] & ok
        near = np.exp(-length / 700) * ok
        err = angle[r, np.arange(10), target]
        shared.extend(
            [
                ok,
                near,
                view,
                rev,
                err * ok / 180,
                (motion * axis).sum(2) * ok,
                (motion[r, target] * axis).sum(2) * ok,
                recent[r, target] & ok,
            ]
        )
        outcomes.append((response * axis).sum(2) * ok)
        if not same:
            # Hold the earlier target coordinates fixed when measuring turns.
            pose = before.copy()
            pose[:, :, 3:5] = now[:, :, 3:5]
            end = degrees(pose)[r, np.arange(10), target]
            outcomes.append((err - end) * ok / 180)
            weights = [near, view | rev, damage > 0, recent]
    return np.stack(shared, 2), np.stack(outcomes, 2), np.stack(weights, 2), peer


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    x, y, w, peer = design(d, h)
    y = y.clip(-1, 1)
    state = context(d, h)[0]
    win = d.win.to_numpy()
    rows = []

    def pool(a):
        z = np.concatenate([a, (a[..., None] * w[:, :, None, :]).reshape(len(h), 10, -1)], axis=2)
        return np.c_[state, (z * live[:, :, None]).reshape(len(h), 2, 5, -1).sum(2).reshape(len(h), -1)]

    for split in ("teams", "maps"):
        raw = {k: np.full(n, np.nan) for k in ("state", "action", "expected", "residual", "rotated")}
        loss = np.zeros((n, 2))
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            model = Ridge(alpha=50).fit(x[tr][live[tr]], y[tr][live[tr]])
            pred = model.predict(x.reshape(-1, x.shape[2])).reshape(y.shape)
            residual = y - pred
            loss[te] = np.stack(
                [
                    ((v[te] ** 2) * live[te, :, None]).sum((1, 2)) / live[te].sum(1).clip(min=1) / 4
                    for v in (y, residual)
                ],
                1,
            )
            for key, a in [
                ("state", None),
                ("action", y),
                ("expected", pred),
                ("residual", residual),
                ("rotated", residual[np.arange(len(h))[:, None], peer]),
            ]:
                z = state if a is None else pool(a)
                raw[key][te] = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], win[tr]).predict_proba(z[te])[:, 1]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        adjusted = {k: np.clip(base + 0.5 * (v - raw["state"]), 0, 1) for k, v in raw.items()}
        weight = weights(dev)
        for name, ps in [("direct", raw), ("adjusted", adjusted)]:
            for key, p in ps.items():
                if key == "residual":
                    continue
                u = (p - win[:n]) ** 2
                v = (ps["residual"] - win[:n]) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=name,
                        control=key,
                        zero_mse=weight @ loss[:, 0],
                        forecast_mse=weight @ loss[:, 1],
                        reference=weight @ u,
                        brier=weight @ v,
                        ece=score(ps["residual"], win[:n], weight)["ece"],
                        **interval(dev, weight, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replysurprise.csv", index=False)


if __name__ == "__main__":
    main()
