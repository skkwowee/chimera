"""Spectator-only ablation of incoming projected threat across eight path/time combinations."""

import numpy as np
import pandas as pd
from delayrisk16 import data, fit
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from pressurearc16 import design
from social16 import peer_index


def paths(h, r, j):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    e = (1 - j[:, None] // 5) * 5 + np.arange(5)
    a = r[:, None]
    dist, aim = angles(x)
    v = np.load(OUT / "pastview-local.npz")
    clear = ~v["smoke"][a, -1, e, j[:, None]] & (v["flash"][a, -1, e] <= 0)
    weight = clear * (0.25 + 0.5 * aim[a, e, j[:, None]] + 0.25 * np.exp(-dist[a, e, j[:, None]] / 800))
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    rays = grid[a, e * 5 + j[:, None] % 5, :, :2].mean(4, dtype=np.float32)
    assert rays.shape == (len(r), 5, 2, 2, 4)
    assert not rays[~live[a, e]].any()
    assert rays[:, :, 0].any((1, 2, 3)).all()
    score = rays * weight[:, :, None, None, None]
    forward = score[:, :, 0]
    ix = np.arange(len(r))
    best = forward.max((2, 3)).argmax(1)
    peak = forward[ix, best]
    wrong = peer_index(live)[a, e] % 5
    shifted = rays[:, :, 0] * weight[ix[:, None], wrong, None, None]
    sums = forward.sum(1)
    extras = sums - peak
    np.testing.assert_allclose(peak.max((1, 2)), forward.max((1, 2, 3)))
    return dict(
        single=peak.mean((1, 2)),
        extra=extras.mean((1, 2)),
        hold=peak[:, :, 0].mean(1),
        go=peak[:, :, 1].mean(1),
        reverse=score[ix, best, 1].mean((1, 2)),
        wrong=shifted.mean((2, 3)).sum(1),
        total=sums.mean((1, 2)),
        joint=sums.max((1, 2)),
    ), (forward.max((2, 3)) > 0).sum(1)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, _, z = data(d, h)
    mask = z["long"][:, -24:].reshape(-1, 3, 8)[:, :2, 4:].max((1, 2)) > 0
    r, j = r[mask], j[mask]
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    y = (t > 0) & (t <= 64)
    f, num = paths(h, r, j)
    _, m, *_ = design(h, r, j)
    np.testing.assert_allclose(m[:, 3], f["joint"])
    np.testing.assert_allclose(m[:, 4], f["total"])
    np.testing.assert_allclose(f["single"] + f["extra"], f["total"], atol=1e-6)
    base = np.c_[z["long"][mask], m[:, :3]]
    variants = {k: np.c_[base, v] for k, v in f.items()}
    variants["both"] = np.c_[base, f["single"], f["extra"]]
    count = (r < n).sum()
    assert count == 3213 and (r[:count] < n).all()
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"pressurearc-{split}-local.npz")
        for k, v in zip(("r", "j"), (r, j), strict=True):
            np.testing.assert_array_equal(old[k], v[:count])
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
        pred.update(peak=old["peak"], sums=old["sums"])
        np.savez(OUT / f"pressurebreadth-{split}-local.npz", r=r[:count], j=j[:count], num=num[:count], **pred)
        for scope, keep in dict(all=r < n, one=(r < n) & (num == 1), multi=(r < n) & (num >= 2)).items():
            ix = np.flatnonzero(keep)
            frame = d.iloc[r[ix]].reset_index(drop=True)
            w = weights(frame)
            for key, ctrl in [(k, "peak") for k in variants] + [
                ("single", "reverse"),
                ("single", "hold"),
                ("single", "go"),
                ("total", "wrong"),
                ("both", "single"),
                ("sums", "single"),
            ]:
                p, q = pred[key][ix], pred[ctrl][ix]
                loss = (y[ix] - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        n=len(ix),
                        events=y[ix].sum(),
                        rate=w @ y[ix],
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(frame, w, (y[ix] - q) ** 2 - loss),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pressurebreadth.csv", index=False)
    print(out.query("scope=='all' or (model=='single' and control=='peak')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
