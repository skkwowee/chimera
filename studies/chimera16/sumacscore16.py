"""First responder, joint response and value after a teammate falls.

Development only. Score each qualifying death once. First samples
earliest such death per round. Quiet requires every living helper
to have no estimated sight in three samples and no recent shot.
No restriction to future contacts in prospective forecasts. The
cohort conditioned on the observed first link is retrospective.
Intervals resample series, keeping predictions fixed.

A multiple response requires at least two helpers dealing or taking
firearm HP involving the killer within the window. The independent
baseline treats each helper's linear Fire estimate as a Bernoulli
probability. Merge combines Solo's first-helper law with Flat's
conditional endings. Its win diagnostic uses the simple average
of both win forecasts. All alerts choose the first threshold crossing
in the round. Lead measures time to the named event.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from leanwarn16 import bounds
from rotateroute16 import bootstrap
from sumacnet16 import EXCHECK, EXTRA, MAIN, SPLITS, TEST, labels, path


def digest(x, q, w):
    return dict(
        opener=x,
        identity=x[:, :16].reshape(-1, 4, 4).sum(2),
        ending=q,
        link=1 - q[:, 0],
        multi=q[:, 5:].sum(1),
        trade=q[:, [3, 4, 7, 8, 9, 10]].sum(1),
        other=q[:, 9:].sum(1),
        isolated=q[:, 2],
        survive=q[:, 3] + q[:, 7],
        down=q[:, 2::2].sum(1),
        win=w,
    )


def source():
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    k, loc, live, truth = labels(t)
    a, b, win = truth.T
    y = digest(np.eye(17)[a], np.eye(11)[b], win)
    assert (y["link"] == y["identity"].sum(1)).all()
    assert ((t["trade"][loc] * live).sum(1) == y["trade"]).all()
    wait = np.where(live, t["wait"][loc], 999).min(1)
    hits = np.where(live, t["delay"][loc], 999)
    lead, multi = np.sort(hits, axis=1)[:, :2].T
    np.testing.assert_array_equal(multi < 999, y["multi"])
    return (
        t,
        k,
        loc,
        live,
        truth,
        y,
        dict(
            link=lead,
            multi=multi,
            trade=wait,
            other=wait,
            survive=wait,
            isolated=t["selfdeath"][k + np.minimum(a // 4, 3).clip(max=live.sum(1) - 1)],
        ),
    )


def independent(v):
    none = (1 - v).prod(1)
    single = sum(v[:, j] * (1 - np.delete(v, j, 1)).prod(1) for j in range(4))
    return dict(multi=(1 - single - none).clip(0, 1), link=1 - none)


def predictions(s, t, k, loc, live):
    p = {}
    for name in MAIN + EXTRA + (TEST + EXCHECK if s == "strict" else ()):
        with np.load(path(s, name)) as f:
            for key in ("r", "e"):
                np.testing.assert_array_equal(f[key], t[key][k])
            v = f["pred"].astype(float)
            if v.shape[1] == 1:
                p[name] = dict(win=v[:, 0])
                continue
            p[name] = digest(v[:, :17], v[:, 17:28], v[:, 28])
            if name == "flat":
                prob = v[:, 29:].reshape(-1, 16, 10)
                conditional = prob / prob.sum(2, keepdims=True).clip(min=1e-18)
    x = p["solo"]["opener"]
    q = np.c_[x[:, 16], (x[:, :16, None] * conditional).sum(1)]
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
    p["merge"] = digest(x, q, 0.5 * (p["solo"]["win"] + p["flat"]["win"]))
    if s == "strict":
        for tag in ("fire", "path", "touch"):
            p[tag] = independent(live * t[tag + "_link"][loc])
    return p


def alerts(rows, d, t, k, p, y, delays):
    for goal, cuts in dict(
        link=[0.5, 0.7],
        trade=[0.2, 0.4],
        other=[0.05, 0.1],
        multi=[0.1, 0.2],
        isolated=[0.15, 0.25],
        survive=[0.2, 0.3],
    ).items():
        for key in ("chain", "raw", "solo", "flat", "merge", "stages", "fire"):
            if goal not in p[key]:
                continue
            v = p[key][goal]
            for cut in cuts:
                ix = np.flatnonzero(v >= cut)
                if len(ix) < 20:
                    continue
                ix = ix[first(t["r"][k[ix]], t["clock"][k[ix]], v[ix])]
                hit = ix[y[goal][ix] > 0]
                delay = delays[goal][hit]
                assert (delay <= 128).all() and (delay > 0).all()
                lo, hi = bounds(y[goal][ix] > 0, d.series.to_numpy()[t["r"][k[ix]]])
                rows.append(
                    dict(
                        split="strict",
                        scope="alert",
                        model=key,
                        task=goal,
                        cut=cut,
                        n=len(ix),
                        hits=len(hit),
                        false=len(ix) - len(hit),
                        score=v[ix].mean(),
                        rate=len(hit) / len(ix),
                        low=lo,
                        high=hi,
                        lead=np.median(delay) / 64 if len(hit) else np.nan,
                        second=(delay > 64).sum(),
                        early=(delays["link"][hit] > 32).sum(),
                    )
                )


def run(rows, d, s, data):
    t, k, loc, live, truth, y, delay = data
    p = predictions(s, t, k, loc, live)
    r = t["r"][k]
    first_ix = first(r, t["clock"][k], -k)
    quiet = np.flatnonzero((~live | t["blind"][loc]).all(1))
    pairs = [
        ("direct", "chain"),
        ("direct", "flat"),
        ("direct", "priced"),
        ("direct", "only"),
        ("match", "priced"),
        ("only", "priced"),
        ("direct", "merge"),
        ("direct", "stages"),
        ("direct", "solo"),
        ("raw", "chain"),
        ("raw", "flat"),
        ("chain", "flat"),
        ("chain", "stages"),
        ("solo", "chain"),
        ("solo", "merge"),
        ("flat", "merge"),
        ("raw", "merge"),
    ]
    for name, ix in dict(
        all=np.arange(len(k)), first=first_ix, quiet=quiet, choice=np.flatnonzero(live.sum(1) > 1)
    ).items():
        boot = bootstrap(d, r[ix])
        tests = pairs.copy()
        if s == "strict":
            tests.extend(
                [("fire", "merge"), ("fire", "chain"), ("fire", "solo"), ("touch", "chain"), ("path", "chain")]
            )
            if name in ("all", "quiet"):
                tests.extend([(j, "chain") for j in TEST] + [(j, "stages") for j in EXCHECK])
        for goal, z in y.items():
            cost = {m: ((v[goal][ix] - z[ix]) ** 2).reshape(len(ix), -1).sum(1) for m, v in p.items() if goal in v}
            for ref, model in tests:
                if ref not in cost or model not in cost:
                    continue
                a, b = cost[ref], cost[model]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        ref=ref,
                        model=model,
                        n=len(ix),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )
    if s != "strict":
        return
    alerts(rows, d, t, k, p, y, delay)
    for m, v in p.items():
        for goal, prob in v.items():
            if prob.ndim > 1:
                continue
            residual = y[goal] - prob
            ece = abs(np.bincount((prob * 10).astype(int).clip(0, 9), residual)).sum() / len(k)
            rows.append(
                dict(
                    split=s,
                    scope="calibration",
                    model=m,
                    task=goal,
                    n=len(k),
                    score=prob.mean(),
                    rate=y[goal].mean(),
                    ece=ece,
                )
            )
    onset, end, won = truth.T
    groups = dict(
        unlinked=end == 0,
        single=(end >= 1) & (end <= 4),
        multiple=end >= 5,
        other=end >= 9,
        single_loss=end == 2,
        first_survive=(end == 3) | (end == 7),
        first_down=(end > 0) & (end % 2 == 0),
        received=(onset < 16) & (onset % 2 == 1),
        dealt=(onset < 16) & (onset % 2 == 0),
        ties=(delay["multi"] == delay["link"]) & (end > 0),
    )
    for key, take in groups.items():
        b = bootstrap(d, r[take])
        for goal in ("win", "multi", "trade", "other", "survive", "down"):
            obs = y[goal][take]
            pred = p["flat"][goal][take]
            rows.append(
                dict(
                    split=s,
                    scope="observed",
                    task=goal,
                    model=key,
                    n=len(obs),
                    hits=obs.sum(),
                    base=pred.mean(),
                    score=obs.mean(),
                    **b(obs - pred),
                )
            )
    for name in ("solo", "flat", "chain", "raw", "kit"):
        pos = p[name]["identity"].argmax(1)
        use = (live.sum(1) > 1) & (end > 0)
        hit = pos[use] == onset[use] // 4
        rows.append(
            dict(split=s, scope="given", model=name, task="identity", n=len(hit), hits=hit.sum(), score=hit.mean())
        )
    np.savez(OUT / "sumacscore-local.npz", r=r, e=t["e"][k], **p["merge"])


if __name__ == "__main__":
    rows = []
    d = development()[0]
    data = source()
    for s in SPLITS:
        run(rows, d, s, data)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "sumacscore.csv", index=False, float_format="%.9f")
