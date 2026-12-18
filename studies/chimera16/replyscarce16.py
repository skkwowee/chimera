"""Test scarce-gun matchups, holding the first-kill side probabilities fixed."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from replyedge16 import I, J, labels
from replysalvage16 import design
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def controls(q, live):
    a = q.reshape(-1, 2, 5, 5)
    m = a.sum((2, 3), keepdims=True)
    independent = a.sum(2, keepdims=True) * a.sum(3, keepdims=True) / m.clip(min=1e-30)
    for axis in (2, 3):
        np.testing.assert_allclose(independent.sum(axis), a.sum(axis), atol=1e-7)
    perm = peer_index(live)
    rotated = np.take_along_axis(q, 5 * perm[:, I] + perm[:, J] % 5, 1)
    uniform = (live[:, I] & live[:, J]).reshape(a.shape)
    flat = uniform * m / uniform.sum((2, 3), keepdims=True).clip(min=1)
    result = dict(uniform=flat.reshape(q.shape), rotated=rotated, independent=independent.reshape(q.shape), actual=q)
    for p in result.values():
        np.testing.assert_allclose(p.reshape(a.shape).sum((2, 3)), m[:, :, 0, 0], atol=1e-7)
    return result


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live, relative, x = design(d, h)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    gun = inv[:, :, 6:10].any(2) & live
    count = gun.reshape(-1, 2, 5).sum(2)
    mixed = (count == 1) & (live.reshape(-1, 2, 5).sum(2) > 1)
    lone = gun & mixed.repeat(5, axis=1)
    fake = np.take_along_axis(lone, peer_index(live), axis=1)
    assert not (fake & lone).any()
    first = labels(live)[0][:, :50]
    active = first.any(1)
    col = first.argmax(1)
    y = d.win.to_numpy()
    sign = np.where(I < 5, 1, -1)
    route = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[:, -1, I, J, 3]
    close = np.exp(-route / 500)
    opportunity = gun[:, J] & ~gun[:, I]
    challenge = lone[:, I] & gun[:, J]
    flags = dict(
        loss=lone[:, J], kill=lone[:, I], upgrade=opportunity, challenge=challenge, duel=lone[:, J] & ~gun[:, I]
    )

    def features(r, e):
        i, j = I[e], J[e]
        a = x["gear"][r, j]
        s = sign[e][..., None]
        b = relative[r, i, :7] * s
        z = np.stack([close[r, e], gun[r, i], gun[r, j]], -1) * s
        role = np.stack([lone[r, i], lone[r, j]], -1) * s
        pair = (
            np.stack([opportunity[r, e], opportunity[r, e] * close[r, e], challenge[r, e], flags["duel"][r, e]], -1) * s
        )
        shared = np.stack([mixed[r, i // 5], mixed[r, j // 5]], -1) * s
        peer = np.stack([fake[r, i], fake[r, j]], -1) * s
        return np.concatenate([a, b, z, shared, role, pair, peer], -1)

    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"replyduel-{split}-local.npz")["duel"][:, :50]
        ps = controls(q, live[:n])
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        values = {k: np.full_like(q, np.nan) for k in ("base", "mixed", "role", "pair", "peer")}
        for _, _, tr, te in folds(d, split == "maps"):
            train = tr[active[tr]]
            z = features(train, col[train])
            r = np.repeat(te, 50)
            test = features(r, np.tile(np.arange(50), len(te)))
            for key, cols in [
                ("base", slice(None, -10)),
                ("mixed", slice(None, -8)),
                ("role", slice(None, -6)),
                ("pair", slice(None, -2)),
                ("peer", np.r_[0 : z.shape[1] - 8, -2:0]),
            ]:
                reg = LogisticRegression(C=0.15, max_iter=400).fit(z[:, cols], y[train])
                values[key][te] = reg.predict_proba(test[:, cols])[:, 1].reshape(-1, 50)

        def evaluate(task, control, p0, p1, target, idx=None, split=split):
            f = dev if idx is None else dev.iloc[idx]
            w = weights(f)
            u = (p0 - target) ** 2
            v = (p1 - target) ** 2
            rows.append(
                dict(
                    split=split,
                    task=task,
                    control=control,
                    windows=len(f),
                    positive=int(target.sum()),
                    baseline=w @ u,
                    brier=w @ v,
                    ece=score(p1, target, w)["ece"],
                    **interval(f, w, u - v),
                )
            )

        for task, flag in flags.items():
            target = (first[:n] & flag[:n]).any(1).astype(float)
            for control, p in ps.items():
                if control == "actual" or (task in ("loss", "kill") and control == "independent"):
                    continue
                evaluate(task, control, (p * flag[:n]).sum(1), (q * flag[:n]).sum(1), target)
        idx = np.flatnonzero(active[:n])
        for control in ("base", "mixed", "peer"):
            evaluate(
                "conditional_role", control, values[control][idx, col[idx]], values["role"][idx, col[idx]], y[idx], idx
            )
        for key in ("role", "pair"):
            val = values[key]
            if key == "pair":
                evaluate("conditional_pair", "mixed", values["mixed"][idx, col[idx]], val[idx, col[idx]], y[idx], idx)
            diff = val - values["mixed"]
            predictions = {k: (ref + ((p - ps["uniform"]) * diff).sum(1)).clip(0, 1) for k, p in ps.items()}
            for k in ("uniform", "rotated", "independent"):
                evaluate("win_" + key, k, predictions[k], predictions["actual"], y[:n])
    pd.DataFrame(rows).to_csv(OUT / "replyscarce.csv", index=False)


if __name__ == "__main__":
    main()
