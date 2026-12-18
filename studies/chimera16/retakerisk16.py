"""Postplant movement as a competing outcome. Only measured past inputs at prediction."""

import numpy as np
import pandas as pd
from allocate16 import design, interval, score, weights
from history16 import DEST, OUT, development, folds, load_forecasts, windows
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from social16 import peer_index
from value16 import future


def labels(d, h, keep):
    dist = np.load(OUT / "retakelabel-local.npy")
    nxt = future(windows(d, h)[0])[5]
    ii = np.where(keep & (nxt >= 0))[0]
    bomb = np.load(DEST / "clock_local.npy")[ii, None, None, 1:]
    end = h[nxt[ii], -11:, 5:]
    check = np.linalg.norm(end[..., :3] - bomb, axis=-1)
    np.testing.assert_allclose(dist[ii], np.where(end[..., 5] > 0, check, np.nan), atol=0.1)
    delta = dist[:, 0] - dist[:, -1]
    dead = np.load(OUT / "outcomes-local.npz")["when"][:, 5:] > 0
    print("linked", len(ii), "dead with location", np.sum(dead & np.isfinite(delta)))
    # Movement at five seconds if observed. Separate eliminations and missing endpoints.
    return np.select([dead, ~np.isfinite(delta), delta >= 250, delta <= -250], [3, 4, 0, 1], default=2)


def features(h, live, kits, raw):
    x = h[:, -1, 5:]
    route = np.load(OUT / "approachray-local.npz")
    ix = route["ix"]
    np.testing.assert_array_equal(ix, np.flatnonzero(h[:, -1, 0, 13] > 0))
    length = np.zeros_like(kits, dtype=float)
    length[ix] = route["length"]
    elapsed = np.load(DEST / "clock_local.npy")[:, 0, None]
    slack = 40 - elapsed - length / 230 - 10 + 5 * kits
    cash = x[..., 8] / 5000
    gear = x[..., 7] / 5000
    mean = (cash * live).sum(1, keepdims=True) / live.sum(1, keepdims=True).clip(min=1)
    economy = np.stack([cash, gear, mean + 0 * gear, gear * np.exp(-mean), gear * (slack < 10)], -1)
    base = np.dstack([raw["distance"], length / 1500, slack.clip(-10, 10) / 10])
    rich = np.dstack([base, economy])
    motion = raw["behavior"][..., raw["distance"].shape[-1] : raw["distance"].shape[-1] + 3]
    peer = peer_index(h[:, -1, :, 5] > 0)[:, 5:] - 5

    def swap(a):
        return np.take_along_axis(a, peer[..., None], axis=1)

    v = np.load(OUT / "pastview-local.npz")["possible"]
    see = v[:, -5:, 5:, :5]
    seen = v[:, -5:, :5, 5:].transpose(0, 1, 3, 2)
    ahead = np.zeros_like(see[:, 0])
    ahead[ix] = route["possible"][:, :, :, 0].any(-1).transpose(0, 2, 1)
    # Does the specific opponent recently visible to this CT cover the route?
    known = see.any(1)
    danger = seen.any(1)
    sight = np.stack(
        [
            a.sum(-1)
            for a in (see[:, -1], seen[:, -1], known, danger, ahead, known & danger, known & ahead, danger & ahead)
        ],
        -1,
    )
    enemy = peer_index(h[:, -1, :, 5] > 0)[:, :5]
    placebo = np.take_along_axis(ahead, enemy[:, None], axis=2)
    assert (placebo.sum(-1) == ahead.sum(-1)).all()
    wrong = sight.copy()
    wrong[..., -2] = (known & placebo).sum(-1)
    wrong[..., -1] = (danger & placebo).sum(-1)
    straight = np.zeros_like(ahead)
    straight[ix] = route["possible"][:, :, :, 1].any(-1).transpose(0, 2, 1)
    alt = sight.copy()
    alt[..., 4] = straight.sum(-1)
    alt[..., -2] = (known & straight).sum(-1)
    alt[..., -1] = (danger & straight).sum(-1)
    own = np.dstack([rich, motion])
    return dict(
        base=base,
        economy=rich,
        peer=np.dstack([rich, swap(motion)]),
        instant=np.dstack([rich, motion[..., 1:]]),
        swapped_history=np.dstack([rich, swap(motion)[..., :1], motion[..., 1:]]),
        own=own,
        rotated=np.dstack([own, swap(sight)]),
        opponent=np.dstack([own, wrong]),
        history=np.dstack([own, sight[..., [0, 1, 2, 3, 5]]]),
        coverage=np.dstack([own, sight[..., :6]]),
        straight=np.dstack([own, alt]),
        full=np.dstack([own, sight]),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    keep, live, kits, state, raw = design(h)
    y = labels(d, h, keep)
    x = features(h, live, kits, raw)
    ix = np.flatnonzero(keep[:n])
    w = weights(dev.iloc[ix])
    target = np.eye(5)[y]
    print("windows", len(ix), "classes", target[ix][live[ix]].sum(0))

    def pool(p, i):
        return (p * live[i, :, None]).sum(1) / live[i].sum(1, keepdims=True)

    rows = []
    for split in ("teams", "maps"):
        probs = {k: np.zeros((n, 5, 5)) for k in x}
        beta = np.zeros((n, 2))
        all_beta = np.zeros((n, 4))
        classes = [0, 1, 3, 4]
        for _, _, tr, te in folds(d, split == "maps"):
            tr, te = tr[keep[tr]], te[keep[te]]
            if not len(te):
                continue
            for k, z in x.items():
                model = LogisticRegression(C=0.2, max_iter=400).fit(z[tr][live[tr]], y[tr][live[tr]])
                a, b = np.where(live[te])
                probs[k][te[a], b] = model.predict_proba(z[te[a], b])
            model = LogisticRegression(C=0.5, max_iter=300).fit(
                np.c_[state[tr], pool(target[tr], tr)[:, :2]], d.win.to_numpy()[tr]
            )
            beta[te] = model.coef_[0, -2:]
            model.fit(np.c_[state[tr], pool(target[tr], tr)[:, classes]], d.win.to_numpy()[tr])
            all_beta[te] = model.coef_[0, -4:]
        inc = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        w0 = weights(dev)
        for ref, k in (
            ("base", "economy"),
            ("economy", "own"),
            ("peer", "own"),
            ("instant", "own"),
            ("swapped_history", "own"),
            ("own", "full"),
            ("rotated", "full"),
            ("opponent", "full"),
            ("base", "full"),
            ("history", "coverage"),
            ("coverage", "full"),
            ("history", "full"),
            ("straight", "full"),
        ):

            def loss(key, probs=probs):
                p = probs[key][ix]
                np.testing.assert_allclose(p.sum(2), live[ix], atol=1e-6)
                return pool((p - target[ix]) ** 2, ix)

            a, b = loss(ref), loss(k)
            for task, c, e in (
                ("motion", a.sum(1), b.sum(1)),
                ("approach", a[:, 0], b[:, 0]),
                ("withdraw", a[:, 1], b[:, 1]),
                ("elimination", a[:, 3], b[:, 3]),
                ("missing", a[:, 4], b[:, 4]),
                ("other", a[:, 2], b[:, 2]),
            ):
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        model=k,
                        reference=w @ c,
                        brier=w @ e,
                        **interval(dev.iloc[ix], w, c - e),
                    )
                )
            delta = pool(probs[k][ix] - probs[ref][ix], ix)
            p = inc.copy()
            p[ix] = expit(logit(inc[ix].clip(1e-6, 1 - 1e-6)) + (delta[:, classes] * all_beta[ix]).sum(1))
            t = dev.win.to_numpy()
            c, e = (inc - t) ** 2, (p - t) ** 2
            rows.append(
                dict(
                    split=split,
                    task="winner_all",
                    control=ref,
                    model=k,
                    reference=w0 @ c,
                    brier=w0 @ e,
                    ece=score(p, t, w0)["ece"],
                    **interval(dev, w0, c - e),
                )
            )
            diff = delta[:, :2]
            p = inc.copy()
            p[ix] = expit(logit(inc[ix].clip(1e-6, 1 - 1e-6)) + (diff * beta[ix]).sum(1))
            t = dev.win.to_numpy()
            c, e = (inc - t) ** 2, (p - t) ** 2
            rows.append(
                dict(
                    split=split,
                    task="winner",
                    control=ref,
                    model=k,
                    reference=w0 @ c,
                    brier=w0 @ e,
                    ece=score(p, t, w0)["ece"],
                    **interval(dev, w0, c - e),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "retakerisk.csv", index=False)
    print(out[out.task.isin(["motion", "winner"])].to_string(index=False))


if __name__ == "__main__":
    main()
