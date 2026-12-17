"""Separate the risk of losses from the side experiencing them in the next five seconds."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context, interval, score, sequence, weights
from readyorder16 import builder
from sklearn.linear_model import LogisticRegression

GROUP = np.array([[1, 3, 4], [2, 5, 6]])


def features(d, h):
    state, full, valid = context(d, h)
    base = builder(h, state, full)["counts"]
    live = h[..., 5] > 0
    lost = live[:, :-1] & ~live[:, 1:]
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r").any(3)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy").transpose(3, 0, 1, 2)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)

    def team(z):
        return z.reshape(len(d), -1, 2, 5).sum(3)

    def recent(z):
        return ((team(z) > 0) * np.exp(-np.arange(z.shape[1] - 1, -1, -1)[None, :, None] / 4)).max(1)

    delta = team(ready[:, -1:] & live[:, -1:])[:, 0] - team(ready[:, :1] & live[:, -1:])[:, 0]
    history = np.column_stack([recent(lost), recent(contact), team(lost).sum(1) / 5, delta / 5])
    return valid, dict(
        static=base,
        history=np.column_stack([base, history]),
        pooled=np.column_stack([base, history.reshape(len(d), -1, 2).mean(2)]),
    )


def estimate(d, x, maps, n, label):
    known = label != 7
    any_loss = (label >= 1) & (label <= 6)
    side = np.isin(label, GROUP[1]).astype(int)
    second = np.where(label < 3, 0, 1 + (label - 3) % 2)
    prob = np.full((n, 2), np.nan)
    branch = np.full((n, 2, 3), np.nan)
    for _, _, tr, te in folds(d, maps):
        assert not np.intersect1d(tr, te).size
        for j, (mask, y) in enumerate(((known, any_loss), (any_loss, side))):
            a = tr[mask[tr]]
            m = LogisticRegression(max_iter=250).fit(x[a], y[a])
            prob[te, j] = m.predict_proba(x[te])[:, 1]
        a = tr[any_loss[tr]]
        m = LogisticRegression(max_iter=250).fit(np.column_stack([x[a], side[a]]), second[a])
        for s in range(2):
            branch[te, s] = m.predict_proba(np.column_stack([x[te], np.full(len(te), s)]))
    assert np.isfinite(prob).all() and np.isfinite(branch).all()
    return prob, branch


def combine(base, valid, pred, replace):
    p, b = pred
    q = base.copy()
    joint = base[:, GROUP]
    first = joint.sum(2)
    event = first.sum(1)
    if "hazard" in replace:
        event = p[:, 0] * (1 - base[:, 7]) * valid[:, 1:3].any(1)
    q[:, 0] = 1 - base[:, 7] - event
    if "side" in replace:
        first = np.column_stack([1 - p[:, 1], p[:, 1]]) * valid[:, 1:3]
    first = first / first.sum(1, keepdims=True).clip(min=1e-30) * event[:, None]
    cond = (b if "next" in replace else joint) * valid[:, GROUP]
    cond /= cond.sum(2, keepdims=True).clip(min=1e-30)
    q[:, GROUP] = first[..., None] * cond
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-10)
    assert q.min() > -1e-10 and abs(q[~valid]).max() < 1e-10
    return q


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    label = sequence()
    valid, x = features(d, h)
    assert valid[np.arange(len(d)), label].all()
    w = weights(dev)
    y = dev.win.to_numpy()
    truth = np.eye(8)[label[:n]]
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        base = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        q = {"counts": base}
        for key, z in x.items():
            pred = estimate(d, z, split == "maps", n, label)
            np.testing.assert_allclose(combine(base, valid[:n], pred, ()), base, atol=1e-12)
            q[key] = combine(base, valid[:n], pred, ("hazard", "side", "next"))
            if key == "history":
                for branch in ("hazard", "side", "next"):
                    q[branch] = combine(base, valid[:n], pred, (branch,))
        np.savez(OUT / f"hazard-{split}-local.npz", **q)
        forecasts = {
            k: np.clip(old["base"] + ((v - old["geometry"]) * old["values"]).sum(1), 0, 1) for k, v in q.items()
        }
        forecasts["inc"] = old["inc"]
        losses = {
            "sequence": {k: ((v - truth) ** 2).sum(1) for k, v in q.items()},
            "winner": {k: (p - y) ** 2 for k, p in forecasts.items()},
        }
        for task, cost in losses.items():
            for key, ref in [(k, "counts") for k in q if k != "counts"] + [
                ("history", "static"),
                ("history", "pooled"),
                ("history", "inc"),
            ]:
                if ref not in cost:
                    continue
                a, b = cost[ref], cost[key]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        reference=w @ a,
                        brier=w @ b,
                        ece=score(forecasts[key], y, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "hazard.csv", index=False)


if __name__ == "__main__":
    main()
