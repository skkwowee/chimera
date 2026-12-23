"""Crocoite order. Is injury recency just stale health?

Development only. Keep Crocoite Fire post-kill prices, folds and
one-second survival law. Update pose HP where living players took
damage strictly after the pose and through the miss. Prefer directly
reported remaining HP on uniquely keyed firearm events from Allseverity.
For the rest subtract Popfire event losses, an approximation because
dmg_health can round down. Low subtracts one more HP per such event,
floored at one for living players. Also score only misses with no
recorded HP change for any living player after the pose. The refreshed
health affects pricing, leaving the held survival forecast unchanged.
Recompute pricing features in every casualty state. Hit uses injury
recency and aim weighted by recent damage dealt. Shot substitutes firing
recency. Injury alone drops weighted aim. Delayed ends both histories
32 ticks early. Controls are refits. First is first eligible reading
before subset restriction. Clean refits omit every updated miss
in round-price training, holding the survival law fixed. Series intervals hold predictions fixed.
"""

import crocoitefirevalue16 as fire
import numpy as np
import pandas as pd
from crocoitefirevalue16 import ad, co, development, e, g, m, mi, p, py, ra, wu


def refresh(base, z):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    ok = (dst >= 0) & (kind == 0) & (hp > 0)
    keys = (100 * r[ok].astype(np.int64) + dst[ok]) * 10**7 + t[ok]
    order = np.argsort(keys)
    keys = keys[order]
    cumulative = np.r_[0, hp[ok][order].astype(np.int64).cumsum()]
    start = (100 * base["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7
    at = start + base["t"][:, None]

    def through(tick):
        return cumulative[np.searchsorted(keys, tick, "right")]

    stale = at - base["pose_age"][:, None]
    loss = through(at) - through(stale)
    live = z["active"]
    orig = z["x"][:, :, 5]
    with np.load(m.OUT / "alltrain-local.npz") as u:
        code = (100 * u["r"].astype(np.int64) + u["j"]) * 10**7 + u["tick"]
    severity = np.load(m.OUT / "allseverity-local.npy")[:, 0]
    seq = np.argsort(code)
    code = code[seq]
    assert np.all(np.diff(code) > 0)
    freeze = py.r.poses(base)[3]
    final = keys[np.searchsorted(keys, at, "right") - 1]
    target = final - freeze[:, None]
    j = np.searchsorted(code, target).clip(max=len(code) - 1)
    known = (code[j] == target) & (final > stale) & live
    adjusted = np.where(known, severity[seq[j]], orig - loss)
    changed = (loss > 0) & live
    assert (adjusted[live] > 0).all()
    print(
        "updates",
        changed.sum(),
        "exact",
        known.sum(),
        "error",
        np.unique((orig - loss - adjusted)[known], return_counts=True),
    )
    # Sensitivity to event rounding on slots lacking direct HP.
    count = np.searchsorted(keys, at, "right") - np.searchsorted(keys, stale, "right")
    low = np.where(known, adjusted, np.maximum(1, adjusted - count * live))
    return dict(hp=adjusted, changed=changed, known=known, low=np.where(live, low, orig))


def forms(z, live):
    def compute(k):
        x = z["x"].copy()
        if k:
            x[:, :, 5] = z[k]
        return fire.forms(dict(z, x=x), live)

    old = compute(None)
    new = compute("hp")
    low = compute("low")
    return dict(
        base=old["base"],
        previous=old["hit"],
        orig_injury=old["injury"],
        fresh=new["base"],
        full=new["hit"],
        shot=new["full"],
        injury=new["injury"],
        low=low["base"],
        low_hit=low["hit"],
        delayed=new["past"],
        inclusive=new["inclusive"],
    )


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    for k, v in (("prior", "past"), ("straight", "x")):
        x = geo[v][:, :, :3]
        geo[k] = np.linalg.norm(x[:, None] - x[:, :, None], axis=3)
    geo.update(ra.fo.inventory(base))
    geo.update(ra.rays(base))
    geo.update(fire.histories(base))
    geo.update(refresh(base, geo))
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = {}
    for removed in ((), ("actor",), ("priority",), ("actor", "priority")):
        live = sub["active"].copy()
        for role in removed:
            live[np.arange(len(i)), b[role]] = False
        for k, v in forms(sub, live).items():
            banks.setdefault(k, []).append(v)
    banks = {k: np.stack(v, 1) for k, v in banks.items()}
    for k, v in banks.items():
        np.testing.assert_allclose(v[:, 0], models[k][i])
    return models, banks, sub, geo


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, sub, geo = designs(base, b)
    rows = []
    ix = np.arange(len(b["ix"]))
    first = e.first(b, ix)
    clean = ~sub["changed"].any(1)
    y = b["outcome"][:, 2]
    print("unchanged", clean.sum(), flush=True)
    for scope, z in [("training_pool", geo), ("scoring_pool", sub)]:
        for k in ("changed", "known"):
            marks = z[k]
            rows.append(
                dict(panel="audit", scope=scope, design=k, n=len(marks), slots=marks.sum(), affected=marks.any(1).sum())
            )
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        pred, state, _ = co.fit(base, b, arms, w, extra, branch["full"], models, banks, {}, cv)
        for label, key in (("clean_base", "fresh"), ("clean_hit", "full")):
            out = np.full(len(ix), np.nan)
            for train, test in zip(*cv, strict=True):
                te = test[b["ix"]]
                if not te.any():
                    continue
                estimator = wu.price(models[key], train & ~geo["changed"].any(1), base["y"][:, 4], 20)
                out[te] = (estimator(banks[key][te]) * state[te]).sum(1)
            assert np.isfinite(out).all()
            pred[label] = out
        loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
        if split == "strict":
            assert abs(loss["previous"].mean() - 0.142233) < 1e-6
            lead = wu.remaining(b)
            for name in ("fresh", "full", "injury"):
                prob = pred[name]
                i = e.first_crossing(b, prob, 0.8)
                hits = i[y[i] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="all",
                        design=name,
                        n=len(i),
                        one=prob[i].mean(),
                        two=y[i].mean(),
                        hits=len(hits),
                        rounds=len(first),
                        median_s=np.median(lead[hits]),
                    )
                )
            delta = pred["full"] - pred["fresh"]
            for flag in (True, False):
                q = first[clean[first] & ((delta[first] * (2 * y[first] - 1) > 0) == flag)]
                j = q[np.argmax(abs(delta[q]))]
                r = b["frame"].iloc[j]
                print(
                    r.demo,
                    r["round"],
                    b["t"][j],
                    g.slot(b["actor"][j]),
                    pred["fresh"][j],
                    pred["full"][j],
                    y[j],
                    [
                        (g.slot(u), int(sub["take1"][j, u] + 1))
                        for u in np.flatnonzero(sub["active"][j] & (sub["take1"][j] < 32))
                    ],
                )
        pairs = [
            ("clean_base", "clean_hit"),
            ("inclusive", "full"),
            ("base", "fresh"),
            ("base", "previous"),
            ("previous", "full"),
            ("base", "orig_injury"),
            ("fresh", "injury"),
            ("fresh", "shot"),
            ("fresh", "full"),
            ("injury", "full"),
            ("shot", "full"),
            ("delayed", "full"),
            ("low", "low_hit"),
            ("full_direct", "full"),
            ("delay", "full"),
            ("chain", "full"),
        ]
        for scope, i in dict(
            all=ix, first=first, unchanged=ix[clean], first_unchanged=first[clean[first]], changed=ix[~clean]
        ).items():
            p.score(rows, b, split, scope, i, pairs, loss, ["win"], "round")
        print(split, {k: round(loss[k].mean(), 7) for k in models}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteorderhp.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
