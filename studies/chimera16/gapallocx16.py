"""First damage transfer to 45 extra development series. Scored training
only, excluding both test team names. Frozen scores. First-pair targets are
undirected with fractional credit for simultaneous pairs and ranking ties.
Calls select first crossing per round and include false alarms. Late hits
condition retrospectively on first firearm damage 1 to 3 seconds ahead.
"""

import numpy as np
import pandas as pd
from gapallocevent16 import scores
from gaplanehold16 import transfer
from gaplanes16 import OUT, LogisticRegression, StandardScaler, calls, development, inputs, load_forecasts

CACHE = OUT / "gapallocx-extra-local.npz"


def fit_extra(d, h, n):
    r, models, masks = inputs(d, h)
    live = h[:, -1, :, 5] > 0
    rows, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    np.testing.assert_array_equal(r, rows)
    j += 5
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    times = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    y = ((times > 0) & (times <= 192)).any(1)
    pred = {k: np.full(len(r), np.nan) for k in models}
    for _, _, tr, te in transfer(d, n):
        train, check = np.isin(r, tr), np.isin(r, te)
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        for key, x in models.items():
            sc = StandardScaler()
            fit = LogisticRegression(C=0.1, max_iter=200, tol=1e-5).fit(sc.fit_transform(x[train]), y[train])
            assert fit.n_iter_.max() < 200 and np.isnan(pred[key][check]).all()
            pred[key][check] = fit.predict_proba(sc.transform(x[check]))[:, 1]
    test = r >= n
    benchmark = pd.read_csv(OUT / "gaplanetransfer.csv").query("scope=='all' and ref=='base'").set_index("model")
    for key, p in pred.items():
        np.testing.assert_array_equal(np.isfinite(p), test)
        np.testing.assert_allclose(((p[test] - y[test]) ** 2).mean(), benchmark.loc[key, "brier"], atol=1e-10)
    np.savez_compressed(
        CACHE,
        r=r[test],
        i=i[test],
        j=j[test],
        quiet_forward=masks["quiet_forward"][test],
        **{k: v[test] for k, v in pred.items()},
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    if not CACHE.exists():
        fit_extra(d, h, n)
    live = h[n:, -1, :, 5] > 0
    multi = live.reshape(-1, 2, 5).sum(2).min(1) >= 2
    eligible = live[:, :5, None] & live[:, None, 5:]
    view = np.load(OUT / "pastview-local.npz")["possible"][n:, -1]
    hidden = ~((view[:, :5, 5:] | view[:, 5:, :5].transpose(0, 2, 1)) & eligible).any((1, 2))
    with np.load(CACHE) as f:
        r, i, j = f["r"] - n, f["i"], f["j"] - 5
        for a, b in zip((r, i, j), np.where(eligible), strict=True):
            np.testing.assert_array_equal(a, b)
        risk = f["forward"]
        options = {}
        for model, key in [("matched", "forward"), ("backward", "reverse"), ("base", "base")]:
            q = np.zeros(eligible.shape)
            q[r, i, j] = f[key]
            options[model] = q / q.sum((1, 2), keepdims=True)
    a = options["matched"]
    options["independent"] = a.sum(1, keepdims=True) * a.sum(2, keepdims=True)
    options["uniform"] = eligible / eligible.sum((1, 2), keepdims=True)
    extra = d.iloc[n:]
    rd = extra.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = extra.seconds.to_numpy()
    assert np.unique(rd).size == 1037
    selected = calls(rd[r], sec[r], risk, (multi & hidden)[r], 0.50)
    alert = np.zeros(len(extra), bool)
    alert[r[selected]] = True
    assert alert.sum() == len(selected)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[n:, :, :, 0]
    clock = np.where(gun > 0, gun, 999)
    tick = clock.min((1, 2))
    hit = tick <= 192
    directed = (clock == tick[:, None, None]) & hit[:, None, None]
    first = directed[:, :5, 5:] | directed[:, 5:, :5].transpose(0, 2, 1)
    assert not (first & ~eligible).any()
    count = first.sum((1, 2))
    np.testing.assert_array_equal(count > 0, hit)
    target = first.reshape(-1, 25) / count.clip(min=1)[:, None]
    results = {}
    for model, p in options.items():
        np.testing.assert_allclose(p.sum((1, 2)), 1)
        if model == "independent":
            for axis in [1, 2]:
                np.testing.assert_allclose(p.sum(axis), a.sum(axis))
        results[model] = scores(p.reshape(-1, 25), target)
    g = pd.factorize(extra.series)[0]
    m = g.max() + 1
    assert m == 45
    w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
    output = []
    for scope, mask in dict(
        all=hit,
        unique=count == 1,
        late=hit & (tick >= 64),
        multi_hidden=multi & hidden & hit,
        multi_hidden_late=multi & hidden & hit & (tick >= 64),
        first_alert=alert,
    ).items():
        group = g[mask]
        den = w @ np.bincount(group, minlength=m)
        for task, matched in results["matched"].items():
            if scope == "first_alert" and task == "logloss":
                continue
            for model, res in results.items():
                score = res[task]
                gain = (matched[mask] - score[mask]) * (-1 if task == "logloss" else 1)
                total = np.bincount(group, gain, minlength=m)
                lo, hi = np.quantile((w @ total) / den, [0.025, 0.975])
                output.append(
                    dict(
                        scope=scope,
                        n=mask.sum(),
                        rounds=np.unique(rd[mask]).size,
                        series=np.unique(group).size,
                        hits=(hit & mask).sum(),
                        ties=(mask & (count > 1)).sum(),
                        median_seconds=np.median(tick[hit & mask]) / 64,
                        metric=task,
                        model=model,
                        score=score[mask].mean(),
                        matched_gain=gain.mean(),
                        low=lo,
                        high=hi,
                        improved=(total > 0).sum(),
                    )
                )
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gapallocx.csv", index=False)
    print(out.query("metric=='top3' or scope=='first_alert'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
