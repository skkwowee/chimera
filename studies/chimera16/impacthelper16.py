"""Identify a potential teammate return at the time of a sampled firearm injury."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactkin16 import features
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def candidates(d, h):
    data = np.load(OUT / "retaliate-local.npz")
    ev = data["event"]
    r, j = np.where((ev[..., 0] > 0) & (ev[..., 5] == 0))
    age, src, prev, left, head, _ = ev[r, j].T
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    t = 16 - age // 8 - 1
    assert ((16 - t) * 8 > age).all()
    live = pose[r, t, :, 5] > 0
    slots = np.arange(10)
    pool = live & (slots // 5 == j[:, None] // 5) & (slots != j[:, None])
    ans = data["answer"][r, j]
    assert not ((ans[:, :, 1] > 0) & (slots != j[:, None]) & ~pool).any()
    idx, k = np.where(pool)
    peer = peer_index(pool)[idx, k]
    e = r[idx]
    lag = ans[idx, k, 1]
    hit = lag > 0
    prior = ans[idx, k, 3:6]
    recent = np.c_[prior > 0, np.where(prior > 0, 1 - prior / 32, 0)]
    elapsed = d.seconds.to_numpy()[r] - age / 64
    base = np.c_[elapsed / 100, j >= 5, prev / 100, left / 100, left == 0, head, pool.sum(1), live.sum(1)][idx]
    z = features(d, h, e, j[idx], k, src[idx], age[idx])
    geom = np.c_[base, z["fine"]]
    full = np.c_[geom, recent]
    ids = np.full(pool.shape, -1)
    ids[idx, k] = np.arange(len(idx))
    alt = ids[idx, peer]
    assert (alt >= 0).all()
    variants = dict(
        base=base,
        prior=np.c_[base, recent],
        coarse=np.c_[base, z["coarse"], recent],
        geom=geom,
        full=full,
        wrong=full[alt],
        wrong_geom=np.c_[geom[alt], recent],
    )
    return r, j, idx, k, variants, hit, lag, prior


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, x, y, lag, prior = candidates(d, h)
    e = r[idx]
    scored = e < n
    f = d.iloc[e[scored]].reset_index(drop=True)
    w = weights(f)
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {key: np.full(scored.sum(), np.nan) for key in x}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(e, tr))
            b = np.flatnonzero(np.isin(e, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for key, z in x.items():
                sc = StandardScaler()
                fit = LogisticRegression(C=0.01, max_iter=400).fit(sc.fit_transform(z[a]), y[a])
                assert fit.n_iter_.max() < 400 and np.isnan(pred[key][b]).all()
                pred[key][b] = fit.predict_proba(sc.transform(z[b]))[:, 1]
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez(OUT / f"impacthelper-{split}-local.npz", r=e[scored], j=j[idx[scored]], k=k[scored], **pred)
        for key, ctrl in [
            ("prior", "base"),
            ("full", "prior"),
            ("full", "coarse"),
            ("full", "geom"),
            ("full", "wrong"),
            ("full", "wrong_geom"),
        ]:
            p, q = pred[key], pred[ctrl]
            loss = (p - y[scored]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    n=len(p),
                    hits=y[scored].sum(),
                    brier=w @ loss,
                    **interval(f, w, (q - y[scored]) ** 2 - loss),
                )
            )
        for key, p in pred.items():
            order = np.lexsort((k[scored], -p, idx[scored]))
            chosen = order[np.unique(idx[order], return_index=True)[1]]
            for threshold in (0, 0.1, 0.2, 0.3):
                call = chosen[p[chosen] >= threshold]
                hit = call[y[call]]
                calls.append(
                    dict(
                        split=split,
                        model=key,
                        threshold=threshold,
                        injuries=(r < n).sum(),
                        available=len(chosen),
                        calls=len(call),
                        hits=len(hit),
                        false_alarms=len(call) - len(hit),
                        delayed=(lag[hit] >= 16).sum(),
                        fresh=(~prior[hit].any(1)).sum(),
                        mean=p[call].mean() if len(call) else np.nan,
                        precision=y[call].mean() if len(call) else np.nan,
                        median_lead=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impacthelper.csv", index=False)
    print(out.round(6).to_string(index=False))
    alerts = pd.DataFrame(calls)
    alerts.to_csv(OUT / "impactcalls.csv", index=False)
    print(alerts.query("split=='maps' and threshold in [0,.2]").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
