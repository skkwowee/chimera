"""Hold unordered encounter probability constant while learning who wins each duel."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from replyedge16 import I, J, labels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def build(h):
    s = h[:, -1]
    live = s[:, :, 5] > 0
    who = peer_index(live)
    a, b = I[:25], J[:25]
    z = np.load(OUT / "pastview-local.npz")
    seen = z["possible"][:, -3:]
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0, :2].mean((3, 4))
    item, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    theta = degrees(s)
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    r = np.arange(len(h))[:, None]

    def player(i, j):
        aim = np.exp(-theta[:, i, j] / 20)
        v = seen[:, -1, i, j]
        move = grid[:, i * 5 + j % 5].max(2)
        return np.stack(
            [
                s[:, i, 5] / 100,
                s[:, i, 6] / 100,
                s[:, i, 7] / 5000,
                ready[:, i],
                item[:, i] == 4,
                ammo[:, i].clip(0, 30) / 30,
                shots[:, -1, i] / 5,
                shots[:, :, i].sum(1) / 10,
                aim,
                aim * v,
                v,
                seen[:, :, i, j].mean(1),
                move,
                move * aim,
                z["flash"][:, -1, i].clip(0, 2) / 2,
                np.linalg.norm(s[:, i, :2] - h[:, -2, i, :2], axis=2) / 125,
            ],
            2,
        ).astype("f")

    delta = player(a, b) - player(b, a)
    close = np.exp(-np.linalg.norm(s[:, a, :3] - s[:, b, :3], axis=2) / 800)
    neutral = np.stack([close, s[:, a, 13], np.ones_like(close)], 2)
    x = np.concatenate([neutral, delta, delta * close[:, :, None]], 2)
    return dict(duel=x, peer=x[r, who[:, a] * 5 + who[:, b] % 5], equipment=x[:, :, :11])


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    fields = build(h)
    state = context(d, h)[0]
    first, _ = labels(h[:, -1, :, 5] > 0)
    rev = J[:25] * 5 + I[:25]
    pair = first[:, :25] | first[:, rev]
    active = pair.any(1)
    ix = np.flatnonzero(active[:n])
    col = pair.argmax(1)
    truth = np.c_[~active, first[:, :25].any(1), first[:, rev].any(1)].astype(float)
    rows = []
    for split in ("teams", "maps"):
        q = np.load(OUT / f"replyedge-{split}-local.npz")["grid"]
        mass = q[:, :25] + q[:, rev]
        orig = q[:, :25] / mass.clip(min=1e-30)
        prob = {"edge": orig, **{k: np.full_like(orig, np.nan) for k in fields}}
        value = np.full((n, 3), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            train = tr[active[tr]]
            for key, z in fields.items():
                model = LogisticRegression(C=0.25, max_iter=300).fit(z[train, col[train]], truth[train, 1])
                prob[key][te] = model.predict_proba(z[te].reshape(-1, z.shape[2]))[:, 1].reshape(-1, 25)
            model = LogisticRegression(C=0.25, max_iter=300).fit(np.c_[state[tr], truth[tr]], d.win.to_numpy()[tr])
            for j in range(3):
                value[te, j] = model.predict_proba(np.c_[state[te], np.tile(np.eye(3)[j], (len(te), 1))])[:, 1]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        swing = value[:, 1] - value[:, 2]
        win = {k: np.clip(base + 0.5 * (mass * (v - orig)).sum(1) * swing, 0, 1) for k, v in prob.items()}
        directed = {}
        for key, pr in prob.items():
            a = q.copy()
            a[:, :25] = mass * pr
            a[:, rev] = mass * (1 - pr)
            np.testing.assert_allclose(a.sum(1), 1, atol=1e-6)
            directed[key] = a
        np.testing.assert_allclose(directed["edge"], q, atol=1e-10)
        np.savez(OUT / f"replyduel-{split}-local.npz", value=value, **directed)
        for name, idx, y, ps in [
            ("first_pair", np.arange(n), first[:n].astype(float), directed),
            ("killer_side", ix, truth[ix, 1], {k: v[ix, :25].sum(1) / mass[ix].sum(1) for k, v in directed.items()}),
            ("given_pair", ix, truth[ix, 1], {k: v[ix, col[ix]] for k, v in prob.items()}),
            ("win", np.arange(n), dev.win.to_numpy(), win),
        ]:
            f = dev.iloc[idx]
            w = weights(f)
            u = (ps["edge"] - y) ** 2
            if y.ndim == 2:
                u = u.sum(1)
            for key, p in ps.items():
                v = (p - y) ** 2
                if y.ndim == 2:
                    v = v.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=name,
                        model=key,
                        windows=len(f),
                        reference=w @ u,
                        brier=w @ v,
                        accuracy=w @ ((p >= 0.5) == y) if y.ndim == 1 else w @ (p.argmax(1) == y.argmax(1)),
                        ece=score(p, y, w)["ece"] if y.ndim == 1 else np.nan,
                        **interval(f, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replyduel.csv", index=False)


if __name__ == "__main__":
    main()
