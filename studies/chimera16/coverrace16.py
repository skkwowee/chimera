"""Which side hits first after a kill, and does the killer or a teammate engage?"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    past = np.load(OUT / "spraypast-local.npy")
    age = np.where(live & (past[:, :, 3] > 0), past[:, :, 0], 999)
    a = age.argmin(1)
    ids = np.arange(10)
    ally = live & (ids // 5 == a[:, None] // 5) & (ids != a[:, None])
    enemy = live & (ids // 5 != a[:, None] // 5)
    r, b = np.where((age.min(1) < 999)[:, None] & ally.any(1)[:, None] & enemy)
    a = a[r]
    friends = ally[r]
    distance = np.linalg.norm(x[r, :, :3] - x[r, a, None, :3], axis=2)
    nearest = np.where(friends, distance, np.inf).argmin(1)
    first = friends & (ids == nearest[:, None])
    alt = peer_index(live)[r, b]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    aim = np.exp(-degrees(x) / 15)
    rays = np.load(OUT / "cueshift-local.npz")
    proj = np.zeros_like(aim, dtype=bool)
    proj[rays["r"], rays["i"], rays["j"]] = rays["rays"][:, 3]
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -1] > 0
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)

    def person(k):
        return np.c_[x[r, k, 5] / 100, x[r, k, 7] / 5000, ready[r, k], shot[r, k], ammo[r, k].clip(0, 30) / 30]

    def line(i, j):
        z = aim[r, i, j]
        v = view[r, -1, i, j]
        return np.c_[z, v, v * z, view[r, -2, i, j], proj[r, i, j] * z]

    base = np.c_[
        age[r, a] / 128,
        past[r, a, 2],
        enemy[r].sum(1) / 5,
        friends.sum(1) / 5,
        person(a),
        person(b),
        np.exp(-distance[np.arange(len(r)), b] / 800),
        np.exp(-distance[np.arange(len(r)), nearest] / 800),
        line(a, b),
        line(b, a),
    ]
    rows = r[:, None]

    def profile(k, mask, t=-1):
        pos = h[r, t, :, :3]
        rel = pos - pos[np.arange(len(r)), k, None, :]
        dist = np.linalg.norm(rel, axis=2)
        u = rel / dist.clip(min=1)[:, :, None]
        sep = (1 - (u * u[np.arange(len(r)), a, None, :]).sum(2)) / 2
        mask = mask & (h[r, t, :, 5] > 0)

        def pool(z):
            return (z * mask).max(1)

        cols = [pool(np.exp(-dist / 800))]
        angle = aim if t == -1 else oldaim
        for i, j in [(ids, k[:, None]), (k[:, None], ids)]:
            z = angle[rows, i, j]
            v = view[rows, t, i, j]
            cols.extend(pool(f) for f in (z, v, z * v, z * v * sep, z * v * shot[r], z * v * ready[r]))
        return np.column_stack(cols)

    oldaim = np.exp(-degrees(h[:, -2]) / 15)
    near = np.c_[base, profile(b, first)]
    allcover = profile(b, friends)
    prior = profile(b, friends, -2)
    rotated = profile(alt, friends)

    def predict(k):
        return np.column_stack(
            [(friends * proj[rows, i, j] * aim[rows, i, j]).max(1) for i, j in [(ids, k[:, None]), (k[:, None], ids)]]
        )

    step = np.load(OUT / "demosound-local.npz")["events"][:, -1, :, 1]

    def cues(k):
        out = []
        for i, j in [(ids, k[:, None]), (k[:, None], ids)]:
            event = step[rows, j]
            lag = event[..., 1:2] / 32
            point = h[rows, -1, i, :3] * (1 - lag) + h[rows, -2, i, :3] * lag
            audible = (event[..., 0] > 0) & (np.linalg.norm(point - event[..., 3:], axis=2) <= event[..., 2])
            hidden = ~view[rows, -1, i, j]
            z = aim[rows, i, j]
            for v in [audible, shot[rows, j]]:
                out.extend((friends * f).max(1) for f in [v, v * hidden * z, v * proj[rows, i, j]])
        return np.column_stack(out)

    projected = np.c_[near, allcover, predict(b)]
    fields = dict(
        duel=base,
        nearest=near,
        prior=np.c_[near, prior],
        swap=np.c_[near, rotated],
        cover=np.c_[near, allcover],
        outbound=np.c_[near, allcover[:, :7]],
        inbound=np.c_[near, allcover[:, [0, 7, 8, 9, 10, 11, 12]]],
        projected=projected,
        cues=np.c_[projected, cues(b)],
        wrongcue=np.c_[projected, cues(alt)],
        placebo=np.c_[near, allcover, predict(alt)],
    )
    return r, a, b, friends, fields


def labels(r, a, b, friends):
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    gun = np.where((gun > 0) & (gun <= 128), gun, 999)
    t = np.c_[
        gun[r, b, a],
        gun[r, a, b],
        np.where(friends, gun[r, :, b], 999).min(1),
        np.where(friends, gun[r, b], 999).min(1),
    ]
    tie = (t == t.min(1)[:, None]).sum(1) > 1
    return np.where(tie, 0, t.argmin(1) + 1), tie & (t.min(1) < 999)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, a, b, friends, fields = design(h)
    y, tie = labels(r, a, b, friends)
    truth = np.eye(5)[y]

    def pool(p):
        buf = np.zeros((len(d), 2, 4))
        np.add.at(buf, (r, a // 5), p[:, 1:])
        return buf.reshape(len(d), 8)

    x = np.c_[context(d, h)[1], pool(truth)]
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        slope = np.full((n, 8), np.nan)
        pred = {k: np.zeros_like(truth) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            reg = LogisticRegression(C=0.25, max_iter=500).fit(x[tr], d.win.to_numpy()[tr])
            slope[te] = reg.coef_[0, -8:] * ref[te, None] * (1 - ref[te, None])
            train = np.isin(r, tr)
            test = np.isin(r, te)
            if not test.any():
                continue
            for k, v in fields.items():
                model = LogisticRegression(C=0.25, max_iter=400, tol=1e-6).fit(v[train], y[train])
                pred[k][test] = model.predict_proba(v[test])
        for k, p in pred.items():
            np.testing.assert_allclose(p[r < n].sum(1), 1)
            for group, m in dict(all=r >= 0, multiple=(friends.sum(1) > 1) & (np.bincount(r)[r] > 1)).items():
                mask = m & (r < n)
                delta = pool(m[:, None] * (p - pred["nearest"]))[:n]
                q = (ref + 0.5 * (delta * slope).sum(1)).clip(0, 1)
                err = (p[mask] - truth[mask]) ** 2
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        group=group,
                        pairs=mask.sum(),
                        windows=len(np.unique(r[mask])),
                        reply=sum(y[mask] == 1),
                        repeat=sum(y[mask] == 2),
                        support=sum(y[mask] == 3),
                        divert=sum(y[mask] == 4),
                        ties=tie[mask].sum(),
                        race=err.sum(1).mean(),
                        reply_brier=err[:, 1].mean(),
                        support_brier=err[:, 3].mean(),
                        win_brier=w @ (q - win) ** 2,
                        ece=score(q, win, w)["ece"],
                        **interval(dev, w, (ref - win) ** 2 - (q - win) ** 2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "coverrace.csv", index=False)


if __name__ == "__main__":
    main()
