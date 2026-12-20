"""Can two attackers cover the same path into danger from different angles?"""

import numpy as np
import pandas as pd
from delayrisk16 import data, fit
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from social16 import peer_index


def design(h, r, j):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    e = (1 - j[:, None] // 5) * 5 + np.arange(5)
    a = r[:, None]
    dist, aim = angles(x)
    v = np.load(OUT / "pastview-local.npz")
    clear = ~v["smoke"][a, -1, e, j[:, None]] & (v["flash"][a, -1, e] <= 0)
    weight = 0.25 + 0.5 * aim[a, e, j[:, None]] + 0.25 * np.exp(-dist[a, e, j[:, None]] / 800)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    rays = grid[a, e * 5 + j[:, None] % 5, 0, :2].mean(3, dtype=np.float32).reshape(len(r), 5, 8)
    assert not rays[~live[a, e]].any()
    raw = rays * weight[..., None]
    score = raw * clear[..., None]
    u = x[a, e, :2] - x[a, j[:, None], :2]
    u /= np.linalg.norm(u, axis=2, keepdims=True).clip(min=1)
    peer = peer_index(live)[a, e] % 5
    i, k = np.triu_indices(5, 1)
    joint = score[:, i] * score[:, k]
    independent = score.max(2)[:, i] * score.max(2)[:, k]

    def wide(z):
        return (1 - (z[:, i] * z[:, k]).sum(2).clip(-1, 1)) / 2

    def arc(z):
        s = joint * wide(z)[..., None]
        return np.c_[s.max((1, 2)), s.max(1).mean(1), s[:, :, 1].max(1)]

    counts = live[r].reshape(-1, 2, 5).sum(2)
    marginal = np.c_[
        counts,
        score.max((1, 2)),
        score.sum(1).max(1),
        score.sum(1).mean(1),
        independent.max(1),
        joint.max((1, 2)),
        joint.max(1).mean(1),
        joint[:, :, 1].max(1),
    ]
    return raw.max((1, 2)), marginal, arc(u), arc(u[np.arange(len(r))[:, None], peer]), joint.max((1, 2)) > 0


def main():
    d, h, _, _ = development()
    r, j, _, z = data(d, h)
    n = len(load_forecasts()[0])
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    y = (t > 0) & (t <= 64)
    total = y[r < n].sum()
    mask = z["long"][:, -24:].reshape(-1, 3, 8)[:, :2, 4:].max((1, 2)) > 0
    r, j, y, t = r[mask], j[mask], y[mask], t[mask]
    base = z["long"][mask]
    raw, marginal, arc, wrong, double = design(h, r, j)
    count = (r < n).sum()
    print(count, y[:count].sum(), total, double[:count].sum(), flush=True)
    pool = np.c_[base, marginal]
    variants = dict(
        path=base,
        counts=np.c_[base, marginal[:, :2]],
        raw=np.c_[base, marginal[:, :2], raw],
        peak=np.c_[base, marginal[:, :3]],
        sums=np.c_[base, marginal[:, :5]],
        pool=pool,
        arc=np.c_[pool, arc],
        wrong=np.c_[pool, wrong],
    )
    rows = []
    for split in ("teams", "maps"):
        assert (r[:count] < n).all()
        pred = {key: np.full(count, np.nan) for key in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for key, v in variants.items():
                pred[key][b] = fit(v, y, a, b)[:, 1]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"pressurearc-{split}-local.npz", r=r[:count], j=j[:count], **pred)
        for scope, m in dict(open=r < n, double=(r < n) & double).items():
            ix = np.flatnonzero(m)
            frame = d.iloc[r[ix]].reset_index(drop=True)
            w = weights(frame)
            for key, ctrl in [
                ("counts", "path"),
                ("raw", "counts"),
                ("peak", "raw"),
                ("peak", "path"),
                ("sums", "peak"),
                ("pool", "sums"),
                ("pool", "peak"),
                ("pool", "path"),
                ("arc", "pool"),
                ("arc", "wrong"),
            ]:
                p, q = pred[key][ix], pred[ctrl][ix]
                loss = (y[ix] - p) ** 2
                call = p >= 0.2
                hits = call & y[ix]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        n=len(ix),
                        events=y[ix].sum(),
                        total=total,
                        rate=w @ y[ix],
                        mean=w @ p,
                        brier=w @ loss,
                        calls=call.sum(),
                        false=(call & ~y[ix]).sum(),
                        lead=np.median(t[ix][hits]) / 64 if hits.any() else np.nan,
                        **interval(frame, w, (y[ix] - q) ** 2 - loss),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pressurearc.csv", index=False)
    print(out.query("scope=='open'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
