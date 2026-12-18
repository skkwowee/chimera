"""Predict whether a specific first attacker escapes a two-second teammate response."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from replyedge16 import I, J, labels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    valid = live[:, I] & live[:, J]
    r, e = np.where(valid)
    k, v = I[e], J[e]
    helper = (v[:, None] // 5) * 5 + (v[:, None] + np.arange(1, 5)) % 5
    mask = live[r[:, None], helper]
    ready = np.load(OUT / "readystate-local.npy")[:, -1]
    gun = (ready[:, :, 0] >= 4) & (ready[:, :, 1] > 0) & (ready[:, :, 2] == 0)
    aim = np.exp(-degrees(x) / 20)
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0, :2].mean((3, 4), dtype="f").max(2)
    near = np.exp(-np.linalg.norm(x[r[:, None], helper, :3] - x[r, v, None, :3], axis=2) / 700) * mask
    shared = np.c_[
        mask.sum(1),
        k // 5,
        x[r, k, 5] / 100,
        x[r, v, 5] / 100,
        gun[r, k],
        near.max(1),
        near.sum(1),
        aim[r, k, v],
        sight[r, k, v],
        np.exp(-np.linalg.norm(x[r, k, :3] - x[r, v, :3], axis=1) / 700),
    ]

    # Keep the attacker's own engagement with the victim fixed across response controls.
    fire = np.load(OUT / "fireclock-local.npz")["counts"].sum(1) > 0
    shared = np.c_[shared, fire[r, k], aim[r, v, k], sight[r, v, k], grid[r, e], grid[r, v * 5 + k % 5]]
    candidates = (k[:, None] // 5) * 5 + np.arange(5)
    ok = live[r[:, None], candidates] & (candidates != k[:, None])
    distance = np.linalg.norm(x[r[:, None], candidates, :3] - x[r, v, None, :3], axis=2)
    cost = abs(np.exp(-distance / 700) - shared[:, 9, None])
    cost += abs(aim[r[:, None], candidates, v[:, None]] - aim[r, k, v, None])
    cost += sight[r[:, None], candidates, v[:, None]] != sight[r, k, v, None]
    cost += 0.25 * (fire[r[:, None], candidates] != fire[r, k, None])
    alt = np.where(ok.any(1), 5 * (k // 5) + np.where(ok, cost, np.inf).argmin(1), k)
    assert live[r, alt].all()
    back = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 1, :2].mean((3, 4), dtype="f").max(2)

    def links(target, projection=grid):
        a = aim[r[:, None], helper, target[:, None]] * mask
        vis = sight[r[:, None], helper, target[:, None]] & mask
        g = projection[r[:, None], helper * 5 + target[:, None] % 5] * mask
        dist = np.linalg.norm(x[r[:, None], helper, :3] - x[r, target, None, :3], axis=2)
        p = np.exp(-dist / 700) * mask
        return np.c_[
            p.max(1),
            p.sum(1),
            a.max(1),
            vis.any(1),
            (p * a).max(1),
            g.max(1),
            g.sum(1),
            (g * a).max(1),
            (g * gun[r[:, None], helper]).max(1),
        ]

    exact = links(k)
    fields = dict(
        base=shared,
        exact=np.c_[shared, exact],
        rotate=np.c_[shared, links(peer[r, k])],
        matched=np.c_[shared, links(alt)],
        backwards=np.c_[shared, links(k, back)],
        static=np.c_[shared, exact[:, :5]],
    )
    return r, e, mask.any(1), fields


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    first, reply = labels(h[:, -1, :, 5] > 0)
    attacked = first[:, :50]
    state = context(d, h)[0]
    side = J // 5

    def summarize(edge, answer):
        no = edge[:, -1]
        hit = edge[:, :50]
        return np.column_stack(
            [no, *[(hit[:, side == s] * a[:, side == s]).sum(1) for s in (0, 1) for a in (1 - answer, answer)]]
        )

    truth = summarize(first.astype(float), reply.astype(float))
    np.testing.assert_array_equal(truth.sum(1), 1)
    r, e, can, fields = design(h)
    sample = attacked[r, e] & can
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"replyedge-{split}-local.npz")
        prob = {k: np.zeros((n, 50)) for k in fields}
        values = np.full((n, 5), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            train = sample & np.isin(r, tr)
            test = np.isin(r, te) & can
            if not len(te):
                continue
            for key, z in fields.items():
                model = LogisticRegression(C=0.25, max_iter=300).fit(z[train], reply[r[train], e[train]])
                prob[key][r[test], e[test]] = model.predict_proba(z[test])[:, 1]
            val = LogisticRegression(C=0.25, max_iter=300).fit(np.c_[state[tr], truth[tr]], d.win.to_numpy()[tr])
            for j in range(5):
                values[te, j] = val.predict_proba(np.c_[state[te], np.tile(np.eye(5)[j], (len(te), 1))])[:, 1]
        assert np.isfinite(values).all()
        events = {k: summarize(cache["grid"], p) for k, p in prob.items()}
        events.update({k: summarize(cache[k], prob["exact"]) for k in ("state", "reverse")})
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        win = {k: np.clip(ref + 0.5 * ((p - events["state"]) * values).sum(1), 0, 1) for k, p in events.items()}
        idx = np.flatnonzero(sample & (r < n))
        multi = idx[peer_index(h[:, -1, :, 5] > 0)[r[idx], I[e[idx]]] != I[e[idx]]]
        # Static links end with any responder sight and maximum aim-weighted proximity.
        hidden = multi[fields["static"][multi, -2] == 0]
        subs = dev.iloc[r[multi]]
        early = multi[(subs.seconds == subs.groupby(["series", "demo", "round"]).seconds.transform("min")).to_numpy()]
        conditional = {k: v[r[idx], e[idx]] for k, v in prob.items()}
        for name, f, y, ps in [
            ("reply", dev.iloc[r[idx]], reply[r[idx], e[idx]].astype(float), conditional),
            (
                "choice",
                dev.iloc[r[multi]],
                reply[r[multi], e[multi]].astype(float),
                {k: v[r[multi], e[multi]] for k, v in prob.items()},
            ),
            (
                "no_sight",
                dev.iloc[r[hidden]],
                reply[r[hidden], e[hidden]].astype(float),
                {k: v[r[hidden], e[hidden]] for k, v in prob.items()},
            ),
            (
                "first",
                dev.iloc[r[early]],
                reply[r[early], e[early]].astype(float),
                {k: v[r[early], e[early]] for k, v in prob.items()},
            ),
            ("event", dev, truth[:n], events),
            ("unanswered", dev, truth[:n, 1] + truth[:n, 3], {k: p[:, 1] + p[:, 3] for k, p in events.items()}),
            ("win", dev, dev.win.to_numpy(), win),
        ]:
            w = weights(f)
            for key, p in ps.items():
                if key == "exact":
                    continue
                u = (p - y) ** 2
                v = (ps["exact"] - y) ** 2
                if u.ndim == 2:
                    u, v = u.sum(1), v.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=name,
                        control=key,
                        windows=len(y),
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(ps["exact"], y, w)["ece"] if y.ndim == 1 else np.nan,
                        **interval(f, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replychain.csv", index=False)


if __name__ == "__main__":
    main()
