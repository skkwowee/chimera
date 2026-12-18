"""Can listener-specific motion predict a different opponent's next bullet hit?"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from perception16 import channels
from sklearn.linear_model import LogisticRegression


def design(h):
    z = np.load(OUT / "cueshift-local.npz")
    r, i, j, rays = [z[k] for k in ("r", "i", "j", "rays")]
    info = channels(h, True)
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    event = np.load(OUT / "demosound-local.npz")["events"][:, -2, :, 1]
    lag = event[:, None, :, 1:2] / 32
    pos = h[:, -3, :, None, :3] * lag + h[:, -2, :, None, :3] * (1 - lag)
    step = (event[:, None, :, 0] > 0) & (np.linalg.norm(pos - event[:, None, :, 3:], axis=-1) <= event[:, None, :, 2])
    dist = np.linalg.norm(h[:, -2, :, None, :3] - h[:, -2, None, :, :3], axis=-1)
    gun = (shots[:, None, -2, :] > 0) & (dist < 1500)
    side = np.arange(10) // 5
    hidden = (side[:, None] != side) & ~info["unimpaired"][:, 0] & (h[:, -2, None, :, 5] > 0)

    def other(flag):
        cue = flag & hidden
        return cue.sum(2)[r, j] > cue[r, j, i]

    s, g = other(step), other(gun)
    ix = s | g
    r, i, j, rays, s, g = [v[ix] for v in (r, i, j, rays, s, g)]
    x = h[:, -1]
    angle = degrees(x)
    near = np.exp(-angle[r, i, j] / 10)
    speed = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=2) / 125
    now = info["unimpaired"][r, 1, i, j]
    a, b, c, fwd, rev, old, swap = rays.T
    base = np.c_[
        s,
        g,
        near,
        near**3,
        np.exp(-angle[r, j, i] / 10),
        np.exp(-dist[r, i, j] / 800),
        speed[r, i],
        speed[r, j],
        shots[r, -1, i] > 0,
        shots[r, -1, j] > 0,
        info["view"][r, 1, i, j],
        info["flash"][r, 1, i] > 0,
        info["smoke"][r, 1, i, j],
        info["wall"][r, 1, i, j],
        info["unimpaired"][r, 0, i, j],
        now,
        now * near,
        a,
        a * near,
        b,
        b * near,
    ]
    fields = dict(shooter=base)
    for name, v in dict(listener=c, prior=old, reverse=rev, peer=swap, both=fwd).items():
        fields[name] = np.c_[base, v, v * near, v * now, v * b]
    return r, i, j, s, g, fields


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, i, j, s, g, fields = design(h)
    lag = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, i, j, 0]
    hit = ((lag > 0) & (lag <= 32)).astype(float)

    def pool(v):
        return np.bincount(2 * r + i // 5, weights=v, minlength=2 * len(d)).reshape(-1, 2)

    x = np.c_[context(d, h)[1], pool(hit)]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    print(len(r), hit.sum(), flush=True)
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        slope = np.full((n, 2), np.nan)
        pred = {k: np.zeros(len(r)) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            reg = LogisticRegression(C=0.25, max_iter=500).fit(x[tr], d.win.to_numpy()[tr])
            slope[te] = reg.coef_[0, -2:] * ref[te, None] * (1 - ref[te, None])
            train = np.isin(r, tr)
            test = np.isin(r, te)
            if not test.any():
                continue
            for k, v in fields.items():
                model = LogisticRegression(C=0.5, max_iter=400, tol=1e-6).fit(v[train], hit[train])
                pred[k][test] = model.predict_proba(v[test])[:, 1]
        for k, p in pred.items():
            assert (p[r < n] > 0).all()
            for group, m in dict(all=s | g, step=s, gun=g).items():
                mask = m & (r < n)
                delta = pool(m * (p - pred["shooter"]))[:n]
                win = (ref + 0.5 * (delta * slope).sum(1)).clip(0, 1)
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        group=group,
                        pairs=mask.sum(),
                        hits=hit[mask].sum(),
                        pair_brier=np.mean((p[mask] - hit[mask]) ** 2),
                        win_brier=w @ (win - y) ** 2,
                        ece=score(win, y, w)["ece"],
                        **interval(dev, w, (ref - y) ** 2 - (win - y) ** 2),
                    )
                )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cueshiftscore.csv", index=False)


if __name__ == "__main__":
    main()
