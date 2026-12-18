"""Predict whether a lone defender and a reinforcement both occupy the region at +3s."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from splitrace16 import build


def design(d, h):
    ix, ct, state, m = build(d, h)
    dist = m["state"][:, :5, state.shape[1] + 1] * 2000
    local = ct & (dist <= 750)
    sel = np.flatnonzero(local.sum(1) == 1)
    ix = ix[sel]
    anchor = local[sel].argmax(1)
    rank = np.where(ct[sel], dist[sel], np.inf).argsort(1)
    np.testing.assert_array_equal(rank[:, 0], anchor)
    r = np.arange(len(ix))[:, None]
    live = ct[sel][r, rank]

    def slots(x):
        return x[sel, :5][r, rank] * live[..., None]

    def pack(x):
        return x[:, :3].reshape(len(ix), -1)

    base = slots(m["state"])[:, :, state.shape[1] :]
    move = slots(m["motion"][:, :, m["state"].shape[2] :])
    signal = slots(m["cue"][:, :, m["motion"].shape[2] :])
    peer = slots(m["peer"][:, :, m["motion"].shape[2] :])
    # Held type, remaining utility and smoke on current defender-attacker lines.
    held = np.load(OUT / "readystate-local.npy")[ix, -1, 5:, 0] == 2
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, 5:, 1:6]
    smoke = np.load(OUT / "pastview-local.npz")["smoke"][ix, -1, 5:, :5]
    blocked = (smoke & (h[ix, -1, None, :5, 5] > 0)).sum(2)
    util = np.dstack([held, inv, blocked])[r, rank] * live[..., None]
    x = np.c_[state[sel], live, pack(base)]
    motion = np.c_[x, pack(move)]

    # Project short-term progress to the 750-unit boundary. Keep the initial
    # distance fixed in timing and player controls.
    def projected(speed):
        gap = dist[sel][r, rank] - 750
        z = np.stack([np.tanh((gap - k * speed * 250) / 150) for k in (0, 1, 2, 3)], 2)
        return np.c_[motion, pack(z * live[..., None])]

    speed = move[:, :, 0]
    other = slots(m["shuffle"][:, :, m["state"].shape[2] :])[:, :, 0]
    fields = dict(
        boundary=projected(speed),
        earlier=projected(move[:, :, 7]),
        reassigned=projected(other),
        state=x,
        motion=motion,
        swapped=np.c_[x, pack(slots(m["shuffle"][:, :, m["state"].shape[2] :]))],
        cue=np.c_[motion, pack(signal)],
        peer=np.c_[motion, pack(peer), pack(util)],
        full=np.c_[motion, pack(signal), pack(util)],
    )
    return ix, anchor, fields


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, j, fields = design(d, h)
    data = np.load(OUT / "splitall-local.npz")
    linked, a, b = np.intersect1d(ix, data["use"], return_indices=True)
    assert (data["before"][b, 0, j[a]] <= 750.001).all()
    inside = (data["after"][b, 0] <= 750) & data["live"][b]
    stay = inside[np.arange(len(a)), j[a]]
    y = np.full(len(ix), np.nan)
    y[a] = stay & (inside.sum(1) >= 2)
    test = np.flatnonzero(ix < len(dev))
    sub = test[np.isfinite(y[test])]
    assert len(sub) == 2291
    rows = []
    for split in ("teams", "maps"):
        q = {k: np.full(len(ix), np.nan) for k in fields}
        value = np.full(len(ix), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.flatnonzero(np.isin(ix, tr) & np.isfinite(y))
            t = np.flatnonzero(np.isin(ix, te))
            if not len(t):
                continue
            for key, x in fields.items():
                reg = LogisticRegression(C=0.1, max_iter=400).fit(x[train], y[train])
                q[key][t] = reg.predict_proba(x[t])[:, 1]
            x = fields["state"]
            reg = LogisticRegression(C=0.1, max_iter=400).fit(np.c_[x[train], y[train]], d.win.to_numpy()[ix[train]])
            lo, hi = [reg.predict_proba(np.c_[x[t], np.full(len(t), i)])[:, 1] for i in (0, 1)]
            value[t] = hi - lo
        assert np.isfinite(value[test]).all()
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for model in ("boundary", "motion", "full"):
            for key in q:
                if key == model:
                    continue
                for task in ("hold", "win"):
                    u, v = q[key][sub], q[model][sub]
                    f, target = dev.iloc[ix[sub]], y[sub]
                    if task == "win":
                        f, target = dev, dev.win.to_numpy()
                        u, v = ref, ref.copy()
                        v[ix[test]] = (u[ix[test]] + 0.5 * value[test] * (q[model][test] - q[key][test])).clip(0, 1)
                    w = weights(f)
                    loss = (u - target) ** 2
                    new = (v - target) ** 2
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            model=model,
                            control=key,
                            n=len(f),
                            positive=target.sum(),
                            baseline=w @ loss,
                            brier=w @ new,
                            ece=score(v, target, w)["ece"],
                            **interval(f, w, loss - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "splithelp.csv", index=False)


if __name__ == "__main__":
    main()
