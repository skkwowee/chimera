"""What coverage would disappear if a particular defender were eliminated first?"""

import numpy as np
import pandas as pd
from forkmix16 import inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from plantvalue16 import future_plant
from replyedge16 import labels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    s = h[ix, -1]
    live = s[:, :, 5] > 0
    r = np.arange(len(ix))
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    order = z[r, :, c].argsort(1)
    dist = z[r[:, None], order, 5:]
    site = np.load(OUT / "forkscan-local.npz")["seen"][ix[:, None], order, 2]
    lane = np.load(OUT / "forklane-local.npz")["watch"][ix[:, None], order]
    masks = live[:, None, 5:]
    weights = np.exp(-dist / 700) * masks
    # Loss of maximum access when leaving out one player. The runner-up may be absent.
    best = weights.max(2, keepdims=True)
    remaining = np.where(np.eye(5, dtype=bool), 0, weights[:, :, None, :]).max(3)
    gap = best - remaining
    assert (gap >= 0).all()

    def lost(a):
        return a & (a.sum(-1, keepdims=True) == 1)

    def columns(*args):
        return np.concatenate(args, axis=1).transpose(0, 2, 1)

    def lane_loss(v):
        m = lost(v)
        return columns(m.sum((2, 3)) / 4, m[r, :, c].sum(2) / 4)

    role = columns(gap, weights, lost(site))
    view = lane_loss(lane[..., 1])
    full = np.concatenate([role, view], 2)
    peer = peer_index(live)[:, 5:] - 5
    aggregate = np.c_[x["both"], site.sum(2), lane[..., 1].any(4).sum((2, 3)) / 4]
    base = np.concatenate(
        [np.broadcast_to(aggregate[:, None], (len(ix), 5, aggregate.shape[1])), s[:, 5:, 5:8] / [100, 100, 5000]], 2
    )

    def add(*args):
        return np.concatenate([base, *args], 2)

    return (
        ix,
        live[:, 5:],
        peer,
        dict(
            base=base,
            access=add(role),
            view=add(view),
            full=add(full),
            peer=add(full[r[:, None], peer]),
            turn=add(role, lane_loss(lane[..., 2])),
            wall=add(role, lane_loss(lane[..., 0])),
        ),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, peer, fields = design(d, h)
    n = len(dev)
    test = ix[ix < n]
    m = len(test)
    np.testing.assert_array_equal(test, ix[:m])
    first, _ = labels(h[:, -1, :, 5] > 0)
    victim = first[ix, :25].reshape(-1, 5, 5).any(1)
    assert not (victim & ~live).any()
    row, slot = np.where(victim[:m])
    plant = (np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool))[ix]
    rows = []
    for split in ("teams", "maps"):
        risk = np.load(OUT / f"replyedge-{split}-local.npz")["grid"][test, :25].reshape(-1, 5, 5).sum(1)
        assert not (risk[~live[:m]] > 1e-8).any()
        for target, y in [("win", d.win.to_numpy()[ix]), ("plant", plant)]:
            raw = {k: np.full((m, 5), np.nan) for k in fields}
            for _, _, tr, te in folds(d, split == "maps"):
                a, j = np.where(victim & np.isin(ix, tr)[:, None])
                b = np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                assert not np.intersect1d(a, b).size
                for k, x in fields.items():
                    fit = LogisticRegression(C=0.25, max_iter=500).fit(x[a, j], y[a])
                    raw[k][b] = fit.predict_proba(x[b].reshape(-1, x.shape[2]))[:, 1].reshape(-1, 5)
            assert np.isfinite(list(raw.values())).all()
            for scope in ("known", "multiple", "forecast"):
                if scope == "forecast":
                    if target != "win":
                        continue
                    f = dev
                    base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
                    pred = {}
                    for key, z in raw.items():
                        pred[key] = base.copy()
                        pred[key][test] = np.clip(base[test] + 0.5 * (risk * (z - raw["base"])).sum(1), 0, 1)
                    alt = np.take_along_axis(risk, peer[:m], 1)
                    pred["rotated_risk"] = base.copy()
                    pred["rotated_risk"][test] = np.clip(
                        base[test] + 0.5 * (alt * (raw["full"] - raw["base"])).sum(1), 0, 1
                    )
                    obs = f.win.to_numpy()
                else:
                    use = live[row].sum(1) > 1 if scope == "multiple" else np.ones(len(row), bool)
                    f = dev.iloc[test[row[use]]]
                    pred = {k: z[row[use], slot[use]] for k, z in raw.items()}
                    obs = y[row[use]].astype(float)
                w = weights(f)
                for k, v in pred.items():
                    if k == "full":
                        continue
                    u = (v - obs) ** 2
                    loss = (pred["full"] - obs) ** 2
                    rows.append(
                        dict(
                            split=split,
                            target=target,
                            scope=scope,
                            control=k,
                            windows=len(f),
                            reference=w @ u,
                            brier=w @ loss,
                            ece=score(pred["full"], obs, w)["ece"],
                            **interval(f, w, u - loss),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "replyanchor.csv", index=False)


if __name__ == "__main__":
    main()
