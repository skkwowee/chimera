"""After the +16 update, predict the first supporting hit in +32..128.

Only +17..31 counts as too early. Keep early hits in evaluation as
negatives. Estimate team survival through +31 as the product of ally
miss probabilities. Fit late hazards only among training reports without
early support. Multiply predicted survival by the union of late hazards.
No test row is censored on future outcomes. Conditional independence is
a working approximation within each window. Development spectator only.
"""

import numpy as np
import pandas as pd
from crocoitepulseally16 import events, prepare
from crocoitepulseunion16 import delay, development, e, g, m, sample, setup, slot


def candidates(z, use):
    arms, masks, outcome = prepare(z)
    r, u = np.where(masks["all"])
    assert use[r].all()
    # Index the original event clock. Foreground labels are never inputs.
    key = (100 * z["r"][:, None].astype(np.int64) + 10 * np.arange(10) + z["i"][:, None]) * 10**7 + z["t"][:, None]
    count = events(z)
    early = count("pair", 16, 31, key)[r, u] > 0
    late = count("pair", 31, 128, key)[r, u] > 0
    np.testing.assert_array_equal(early | late, outcome[r, u])
    return arms, np.cumsum(use)[r] - 1, u, early, late


def logistic(x, y, train, test):
    a, st = m.transform(x, train)
    return m.expit(st(x[test]) @ m.logistic(a, y[train], penalty=65))


def hazards(cv, x, r, early, late, clean, controls):
    # Predict all held candidates, including those who will hit early.
    pe = np.zeros(len(r))
    pl = np.zeros(len(r))
    pa = np.zeros(len(r))
    pdirect = np.zeros(len(r))
    broad = np.zeros(len(r))
    scaled = np.zeros(len(clean))
    for tr, te in zip(*cv, strict=True):
        a, b = tr[r], te[r]
        pe[b] = logistic(x, early, a, b)
        pl[b] = logistic(x, late, a & clean[r], b)
        if controls:
            pa[b] = logistic(x, late, a & ~early, b)
            pdirect[b] = logistic(x, late & clean[r], a, b)
            broad[b] = logistic(x, early | late, a, b)
            train_any = np.bincount(r[a & (early | late)], minlength=len(clean)) > 0
            scaled[te] = clean[train_any].mean()

    def survive(p):
        miss = np.ones(len(clean))
        np.multiply.at(miss, r, 1 - p)
        return miss

    safe = survive(pe)
    out = {"hazard": safe * (1 - survive(pl))}
    if controls:
        out.update(own=safe * (1 - survive(pa)), direct=1 - survive(pdirect), scaled=scaled * (1 - survive(broad)))
    return out


def team(cv, x, r, obs):
    # Direct hit-level regression on ally maxima and means.
    high = np.full((len(obs), x.shape[1]), -np.inf)
    total = np.zeros_like(high)
    np.maximum.at(high, r, x)
    np.add.at(total, r, x)
    count = np.bincount(r, minlength=len(obs))
    ok = count > 0
    high[~ok] = 0
    mat = np.c_[high, total / count.clip(1)[:, None]]
    p = np.zeros(len(obs))
    for tr, te in zip(*cv, strict=True):
        p[te & ok] = logistic(mat, obs, tr & ok, te & ok)
    return p


def alerts(rows, d, b, split, ps, lead, obs):
    for name in ("hazard", "direct", "pooled"):
        p = ps[name]
        for cut in (0.15, 0.25, 0.35, 0.45):
            sel = e.first_crossing(b, p, cut)
            if not len(sel):
                continue
            good = sel[obs[sel]]
            misses = sel[~obs[sel]]
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="first",
                    design=name,
                    cut=cut,
                    n=len(sel),
                    eligible=len(np.unique(b["r"])),
                    hits=len(good),
                    too_early=(lead[misses] < 16).sum(),
                    no_hit=(lead[misses] > 112).sum(),
                    forecast=p[sel].mean(),
                    observed=obs[sel].mean(),
                    lead=np.median(lead[good]) / 64 if len(good) else np.nan,
                )
            )
            if split == "strict" and name == "hazard" and cut == 0.25:
                for label, ids in (
                    ("hit", good),
                    ("early", misses[lead[misses] < 16]),
                    ("absent", misses[lead[misses] > 112]),
                ):
                    if len(ids):
                        a = ids[p[ids].argmax()]
                        h = d.iloc[b["r"][a]]
                        print(label, h.demo, h["round"], b["t"][a], slot(b["i"][a]), slot(b["j"][a]), p[a], lead[a])


def main():
    d, z = development()[0], sample()
    b, use, units = setup(z)
    arms, r, _u, early, late = candidates(z, use)
    lead = delay(z, use) - 16
    clean = lead >= 16
    obs = clean & (lead <= 112)
    np.testing.assert_array_equal(clean, np.bincount(r[early], minlength=len(obs)) == 0)
    np.testing.assert_array_equal(obs, clean & (np.bincount(r[late], minlength=len(obs)) > 0))
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        ps = hazards(cv, arms["full"], r, early, late, clean, True)
        ps["pooled"] = team(cv, arms["full"], r, obs)
        if split == "strict":
            for name in ("stale", "wrong", "mute", "still"):
                ps[name] = hazards(cv, arms[name], r, early, late, clean, False)["hazard"]
        for scope, (rr, reduce) in units.items():
            meta = d.iloc[rr].reset_index(drop=True)
            err = {k: reduce(((p - obs) ** 2)[:, None]) for k, p in ps.items()}
            for k, v in err.items():
                if k != "hazard":
                    g.summarize(rows, meta, "timely", split, scope, k + "_vs_hazard", ["brier"], v, err["hazard"])
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()}, flush=True)
        alerts(rows, d, b, split, ps, lead, obs)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelaylead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
