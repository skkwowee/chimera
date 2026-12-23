"""Can an impact forecast identify a later trade without selecting survivors?

Impact eligibility uses only -1 poses and the nonfatal damage report.
At +16 restrict to both duelists surviving and live teammates. Deadline
always +128. Impact predictions reused on this subset never get the
survival information. Frozen refits on survivors with -1 inputs, including
the original candidate set. Stale keeps current HP, equipment, event
histories and live mask but uses earlier geometry. Wrong rotates only
the candidate's shooter link within the living enemy side.

A named alert is correct only when that particular ally gets the trade.
A team alert sums disjoint candidate probabilities, capped at one. Each
alert is the first crossing per round with ties broken by probability.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import rotate
from crocoitepulseally16 import at, degrees, development, events, g, m, rays, refresh, sample
from crocoitepulsepath16 import eligible, exchange
from crocoitepulsescore16 import e, plans, slot, timing


def frame(z, t, mask):
    q = np.arange(len(mask))
    i, j = z["i"], z["j"]
    pose = at(z, t).copy()
    if t == -1:
        pose[q, j, 5] = (pose[q, j, 5] - z["dmg"]).clip(0)
    live = pose[:, :, 5] > 0
    peer = rotate(live)
    ids = np.arange(10)
    ally = live & (ids // 5 == j[:, None] // 5) & (ids != j[:, None]) & mask[:, None]
    r, u = np.where(ally)
    s, v = i[r], j[r]
    count = events(z)
    base = np.c_[
        pose[r, u, 5],
        pose[r, u, 7],
        pose[r, u, 8].clip(0, 30),
        pose[r, u, 9],
        pose[r, u, 14] > 0,
        pose[r, s, 5],
        pose[r, s, 7],
        pose[r, s, 14] > 0,
        pose[r, v, 5],
        pose[r, v, 7],
        pose[r, v, 14] > 0,
        z["dmg"][r],
        ally.sum(1)[r],
        u < 5,
        count("shot", t - 32, t)[r, u],
        count("step", t - 32, t)[r, u],
        count("take", t - 32, t)[r, u],
        count("shot", t - 32, t)[r, s],
        count("step", t - 32, t)[r, s],
    ]
    old = rays(z)
    newer = refresh(z) if t == 16 else None

    def links(h):
        p = at(z, h)
        a = degrees(p)
        vis = old[:, 1 if h == -16 else 2] if h < 0 else newer[:, 1]

        def geometry(left, right):
            radius = np.linalg.norm(p[r, left, :3] - p[r, right, :3], axis=1)
            reach = np.exp(-radius / 850)
            line, smoke = vis[r, left, right].T
            aim = np.exp(-a[r, left, right] / 14)
            facing = np.exp(-a[r, right, left] / 14)
            return np.c_[reach, aim, facing, line, smoke, line * aim, line * facing, line * aim * reach]

        scene = np.c_[base, geometry(v, s), np.exp(-np.linalg.norm(p[r, u, :3] - p[r, v, :3], axis=1) / 600)]
        return np.c_[scene, geometry(u, s)], np.c_[scene, geometry(u, peer[r, s])]

    now, wrong = links(t)
    stale, _ = links(-16 if t == -1 else -1)
    return r, u, dict(full=now, wrong=wrong, stale=stale)


def fit(cv, labels, features, train_mask, arm):
    r, u, x = features
    p = np.zeros(labels.shape)
    for tr, te in zip(*cv, strict=True):
        train = (tr & train_mask)[r]
        test = te[r]
        a, st = m.transform(x[arm], train)
        p[r[test], u[test]] = m.expit(st(x[arm][test]) @ m.logistic(a, labels[r[train], u[train]], penalty=65))
    return p


def score(rows, z, d, split, panel, mask, pred, labels, base):
    units = plans(z, mask)
    y = labels.any(1)
    for scope, (r, reduce) in units.items():
        loss = {}
        for k, p in pred.items():
            team = p.sum(1).clip(0, 1)
            loss[k] = reduce(np.c_[(team - y) ** 2, ((p - labels) ** 2).sum(1)])
        for k, v in loss.items():
            if k != base:
                g.summarize(
                    rows,
                    d.iloc[r].reset_index(drop=True),
                    panel,
                    split,
                    scope,
                    k + "_vs_" + base,
                    ["trade", "identity"],
                    v,
                    loss[base],
                )
        if scope == "round":
            print(split, panel, len(r), {k: v.mean(0).round(6).tolist() for k, v in loss.items()})


def alerts(rows, z, d, split, mask, p, labels, time, s):
    top = p.argmax(1)
    for name, prob in (("team", p.sum(1).clip(0, 1)), ("named", p.max(1))):
        for cut in (0.15, 0.25, 0.35):
            sel = e.first_crossing(z, np.where(mask, prob, -1), cut)
            if not len(sel):
                continue
            hit = labels[sel].any(1) if name == "team" else labels[sel, top[sel]]
            good = sel[hit]
            lead = s[good] - time
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="first",
                    design=name,
                    clock=time,
                    cut=cut,
                    eligible=len(np.unique(z["r"][mask])),
                    n=len(sel),
                    hits=len(good),
                    false_calls=len(sel) - len(good),
                    useful=(lead >= 16).sum(),
                    forecast=prob[sel].mean(),
                    observed=hit.mean(),
                    lead=np.median(lead) / 64 if len(good) else np.nan,
                )
            )
            if split == "strict" and cut == 0.25 and name == "named":
                for tag, ix in [("hit", good), ("miss", sel[~hit])]:
                    if len(ix):
                        a = ix[np.argmax(prob[ix])]
                        h = d.iloc[z["r"][a]]
                        print(
                            time,
                            tag,
                            h.demo,
                            h["round"],
                            z["t"][a],
                            slot(z["i"][a]),
                            slot(z["j"][a]),
                            slot(top[a]),
                            prob[a],
                            s[a] - time,
                        )


def main():
    d, z = development()[0], sample()
    q = np.arange(len(z["j"]))
    impact = z["dmg"] < at(z, -1)[q, z["j"], 5]
    late = eligible(z)
    labels = exchange(z)[0]
    s = timing(z)[0]
    assert not (late & ~impact).any()
    assert not (labels[late] & (at(z, 16)[late, :, 5] <= 0)).any()
    print("initial", impact.sum(), labels[impact].sum(), "update", late.sum(), labels[late].sum())
    before = frame(z, -1, impact)
    after = frame(z, 16, late)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pre = {k: fit(cv, labels, before, impact, k) for k in before[2]}
        post = {k: fit(cv, labels, after, late, k) for k in after[2]}
        post["impact"] = pre["full"]
        post["frozen"] = fit(cv, labels, before, late, "full")
        score(rows, z, d, split, "impact", impact, pre, labels, "full")
        score(rows, z, d, split, "surviving", late, post, labels, "full")
        alerts(rows, z, d, split, impact, pre["full"], labels, 0, s)
        alerts(rows, z, d, split, late, post["full"], labels, 16, s)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempoearly.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
