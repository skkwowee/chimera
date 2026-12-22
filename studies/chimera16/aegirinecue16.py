"""Aegirine. Who outside the trio fires next, and whom do they hit?

Development replay study at a helper's nonlethal hit, using pre-impact poses
and event history through impact. K (earlier killer), H (helper), R (recipient)
are excluded from the outside actors. H's other allies have R as anchor and
R's allies have H. Shots have no target label. Stop inclusive at the first
trio death, the original kill's two-second deadline or 16 ticks, whichever
comes first. Damage is modeled conditional on a gun report. Timing bins use
linear interpolation for partial deadlines. Train on fresh directed hits in
other fixtures. Compare against group maxima and the previous role model.
Independent actor survival products estimate the first report. Log hazards
allocate simultaneous risk within each bin, and tied labels share credit.
Brier includes the silent category. Positive differences favor all. Sight
is a standing-ray estimate, not perception. These are spectator forecasts.
"""

import numpy as np
from arfvedsonitecue16 import (
    OUT,
    adjust,
    assemble,
    clocks,
    expit,
    logistic,
    observations,
    pool,
    position,
    slot,
    summarize,
    window,
)
from ferberitecue16 import sight


def history(e, r, t, h, p, x, sev):
    n = len(r)
    i, a = window(e, r, t - 128, 128)
    _, tick, src, dst, g, b, amount = a.T
    age = t[i] - tick
    shot = (src >= 0) & (b == 2) & (g == 1)
    hit = (dst >= 0) & (b == 0) & (amount > 0)
    now = hit & (age == 0)
    hp = x[:, 0, :, 5].copy()
    np.add.at(hp, (i[now], dst[now]), -amount[now])
    hp[np.arange(n), p] = sev[:, 0]
    dead = (dst >= 0) & (b == 1) & (age == 0)
    hp[i[dead], dst[dead]] = 0

    def recent(mask):
        out = np.full((n, 10), 999)
        np.minimum.at(out, (i[mask], src[mask]), age[mask])
        return out

    last = recent(shot)
    second = recent(shot & (age > last[i, src]))
    third = recent(shot & (age > second[i, src]))
    step = recent((b == 3) & (src >= 0))
    eligible = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (g == 1)
    damage = hit & eligible
    wounds = np.full((n, 10, 10), 999)
    np.minimum.at(wounds, (i[damage], src[damage], dst[damage]), age[damage])
    past = recent(eligible & (b == 1) & (age > 0))
    team = np.arange(10)[None, :] // 5 == h[:, None] // 5
    ok = team & (np.arange(10)[None, :] != h[:, None]) & (hp > 0)
    dist = np.linalg.norm(x[:, 0, :, :3] - x[np.arange(n), 0, p, None, :3], axis=2)
    order = np.where(past < 999, past, 128 + dist)
    k = np.where(ok, order, np.inf).argmin(1)
    return k, hp, last, second, third, step, wounds


def future(e, r, t, h, k, p, limit):
    i, a = window(e, r, t, np.minimum(limit, 16))
    _, tick, src, dst, g, b, amount = a.T
    dt = tick - t[i]
    death = (b == 1) & ((dst == k[i]) | (dst == h[i]) | (dst == p[i]))
    stop = np.full(len(r), 999)
    np.minimum.at(stop, i[death], dt[death])
    valid = (src >= 0) & (g == 1) & (dt <= stop[i])
    shot = valid & (b == 2)
    hit = valid & (b == 0) & (amount > 0) & (dst >= 0) & (src // 5 != dst // 5)
    target = np.where(src // 5 == h[i] // 5, p[i], h[i])

    def member(mask):
        out = np.full((len(r), 10), 999)
        np.minimum.at(out, (i[mask], src[mask]), dt[mask])
        return out

    return np.stack([member(shot), member(hit), member(hit & (dst == target)), member(hit & (dst != target))], axis=2)


def views(d, r, t, x, alive, valid):
    rows = np.flatnonzero(valid)
    frame = d.iloc[r[rows]].reset_index(drop=True)
    sec = np.zeros(len(rows))
    for (series, demo), idx in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as file:
            origin = file["rounds"][frame["round"].to_numpy()[idx] - 1, 0]
        sec[idx] = (t[rows[idx]] - 1 - origin) / 64
    frame["seconds"] = sec
    pose = np.zeros((len(rows), 10, 12), "f")
    pose[:, :, :6] = x[rows, 0]
    seen = np.zeros((len(x), 10, 10), bool)
    seen[rows] = sight(dict(frame=frame, cur=pose, live=alive[rows]))
    return seen


def data(d, e, z, b, v):
    r, t, h, p, x, sev = pool(d, e)
    k, hp, last, second, third, step, wounds = history(e, r, t, h, p, x, sev)
    # Thin broad training to a fresh directed hit per 32 ticks.
    n = len(r)
    keep = v["good"] & b["clean"]
    ids = np.r_[np.arange(n), z["index"]]
    k = np.r_[k, z["k"]]
    r, t, h, p, hp, x, last, second, third, step, wounds = (
        a[ids] for a in (r, t, h, p, hp, x, last, second, third, step, wounds)
    )
    limit = np.r_[np.full(n, 16), z["deadline"]]
    labels = future(e, r, t, h, k, p, limit)
    valid = np.r_[keep, z["paired"] & z["trio"]]
    ids = np.arange(10)
    alive = hp > 0
    outside = valid[:, None] & alive & (ids != k[:, None]) & (ids != h[:, None]) & (ids != p[:, None])
    row, actor = np.where(outside)
    friendly = actor // 5 == h[row] // 5
    target = np.where(friendly, p[row], h[row])
    group = row * 2 + (~friendly).astype(int)
    markers = labels[row, actor]
    outcome = np.full((2 * len(r), 4), 999)
    np.minimum.at(outcome, group, markers)
    old = np.stack([v["truth"][:, 2, :2], v["truth"][:, 4, :2]], axis=1).reshape(-1, 2)
    comp = np.repeat(valid, 2)
    np.testing.assert_array_equal(outcome[comp][:, [0, 2]], old[comp])
    print(
        "counts",
        keep.sum(),
        np.bincount((row >= n).astype(int)),
        np.sum(valid[n:] & outside[n:].any(1)),
        "disagreement",
        np.sum(markers[:, 1] < markers[:, 0]),
        flush=True,
    )
    xy, forward = position(x, 0)
    old, previous = position(x, 1)

    def angles(x, f):
        g = x[row] - x[row, actor, None, :]
        g[:, :, 2] -= 16
        dist = np.linalg.norm(g, axis=2).clip(1)
        error = np.rad2deg(np.arccos(((g * f[row, actor, None, :]).sum(2) / dist).clip(-1, 1)))
        incoming = np.rad2deg(np.arccos(((-g * f[row]).sum(2) / dist).clip(-1, 1)))
        return error, dist, incoming

    aim, dist, incoming = angles(xy, forward)
    prior, _, _ = angles(old, previous)
    slots = np.arange(len(row))
    other = alive[row] & (ids // 5 != actor[:, None] // 5) & (ids != target[:, None])
    primary = ids == target[:, None]
    speed = np.linalg.norm(xy - old, axis=2).clip(0, 80) / 64
    own = last[row, actor]
    prev = second[row, actor]
    prev2 = third[row, actor]
    gap = prev - own
    ready = (gap <= 9) & (prev <= 24)
    recent = np.exp(-own / 12)
    activity = np.exp(-last[row] / 12)
    tight = np.exp(-aim / 7)
    old_focus = np.exp(-prior / 7)
    danger = np.exp(-incoming / 10)
    echo = np.exp(-wounds[row, actor] / 16)
    harm = np.exp(-wounds[row, :, actor] / 16)
    fired = np.c_[
        recent,
        own <= 1,
        (own >= 2) & (own <= 5),
        own <= 8,
        ready,
        np.exp(-prev / 12),
        np.exp(-prev2 / 18),
        np.exp(-step[row, actor] / 16),
    ]
    pace = np.c_[
        ready & (own >= 3),
        ready & (own >= 1) & (own <= 2),
        ready & (gap >= 6),
        ready & (prev2 - prev <= 9),
        np.exp(-np.abs(own - gap).clip(0, 999) / 3) * ready,
    ]

    def interaction(mask, focus, broad, threat, activity_recent):
        def peak(v):
            return (mask * v).max(1)

        return np.c_[
            peak(np.exp(-dist / 700)),
            peak(focus),
            peak(np.exp(-broad / 23)),
            peak(old_focus),
            peak(focus * old_focus),
            peak(threat),
            peak(threat * activity),
            peak(focus * activity_recent[:, None]),
            peak(echo),
            peak(harm),
        ]

    static = np.c_[friendly, hp[row, actor] / 100, speed[row, actor], hp[row, target] / 100, other.sum(1)]
    lanes = views(d, r, t, x, alive, valid)
    clear = lanes[row, actor]
    watch = lanes[row, :, actor]

    def rays(mask, focus):
        line = mask & clear
        back = mask & watch
        return np.c_[line.any(1), (line * focus).max(1), (back * danger).max(1), (line * focus * old_focus).max(1)]

    base = np.c_[static, fired, interaction(primary, tight, aim, danger, recent), pace]
    context = interaction(other, tight, aim, danger, recent)
    blind = np.c_[base, context]
    base = np.c_[base, rays(primary, tight)]
    bank = np.c_[base, context, rays(other, tight)]
    assert np.isfinite(bank).all()
    # Same role and same clock, cyclic substitution of a teammate.
    order = np.argsort(group, kind="stable")
    _, start, length = np.unique(group[order], return_index=True, return_counts=True)
    alt = np.roll(order, -1)
    alt[start + length - 1] = order[start]
    rival = alt[np.argsort(order)]
    assert np.array_equal(group[rival], group)
    stale = np.c_[
        static,
        fired,
        interaction(primary, old_focus, prior, danger, recent),
        pace,
        rays(primary, old_focus),
        interaction(other, old_focus, prior, danger, recent),
        rays(other, old_focus),
    ]
    wrong = np.c_[
        static,
        fired[rival],
        interaction(primary, tight, aim, danger, recent[rival]),
        pace[rival],
        rays(primary, tight),
        interaction(other, tight, aim, danger, recent[rival]),
        rays(other, tight),
    ]
    grouped = np.zeros((len(outcome), bank.shape[1]))
    np.maximum.at(grouped, group, bank)
    count = np.bincount(group, minlength=len(outcome))
    grouped = np.c_[count, grouped]
    print("active groups", (count[: 2 * n] > 0).sum(), (count[2 * n :] > 0).sum(), flush=True)
    print(
        "outside/fire",
        [
            (int(np.sum(m)), (markers[m] <= 16).sum(0).tolist())
            for m in (row < n, row >= n, (row >= n) & friendly, (row >= n) & ~friendly)
        ],
        flush=True,
    )
    return dict(
        blind=blind,
        lanes=clear,
        stale=stale,
        wrong=wrong,
        grouped=grouped,
        n=n,
        row=row,
        actor=actor,
        group=group,
        outcome=outcome,
        y=markers,
        base=base,
        bank=bank,
        rival=rival,
        own=own,
        friendly=friendly,
        outside=outside[n:],
        target=target,
        limit=limit[row],
        other=other[slots].any(1),
        focus=tight[slots, target],
        best=(tight * other).max(1),
    )


def setup():
    d, e, z, r, y, b = assemble()
    v = observations(d, e, z, b)
    obj = data(d, e, z, b, v)
    return d, z, r, v, obj


def transform(raw, tr):
    a = raw[tr]
    mean = a.mean(0)
    scale = a.std(0).clip(0.025)

    def standardize(v):
        return np.c_[np.ones(len(v)), ((v - mean) / scale).clip(-5, 5)]

    return standardize(a), standardize


def learn(raw, out, tr, te, deadline, extra=None):
    x, standard = transform(raw, tr)
    s = out[tr, 0]
    g = s <= 16
    h = s <= 8
    w = [logistic(x, g, penalty=72), logistic(x[g], h[g], penalty=72), logistic(x[h], s[h] <= 4, penalty=72)]
    w.extend(logistic(x[g], y[g] <= 16, penalty=72) for y in out[tr, 1:].T)
    weight = np.column_stack(w)
    result = []
    for v in [raw, *(extra or [])]:
        prob = expit(standard(v[te]) @ weight)
        g8 = prob[:, 0] * prob[:, 1]
        g4 = g8 * prob[:, 2]
        d = deadline[te]
        q1 = g4 * np.minimum(d / 4, 1)
        q2 = q1 + (g8 - g4) * np.clip((d - 4) / 4, 0, 1)
        q3 = q2 + (prob[:, 0] - g8) * np.clip((d - 8) / 8, 0, 1)
        result.append(np.c_[q1, q2, q3, q3[:, None] * prob[:, 3:]])
    return result


def prior(v, z, train):
    n = v["n"]
    share = np.minimum(z["deadline"] / 16, 1)
    rates = []
    for j in (2, 4):
        tr = train[:n] & v["good"] & v["allowed"][:n, j]
        x, standard = transform(v["bank"][j][:n], tr)
        test = standard(v["bank"][j][n:])
        shot, hit, kill = (v["truth"][:n, j] <= 16)[tr].T
        cols = [logistic(x, shot, penalty=64), logistic(x[shot], hit[shot], penalty=64)]
        emit, wound = expit(test @ np.column_stack(cols)).T
        g = emit * v["allowed"][n:, j] * share
        rates.append(np.c_[g, g * wound])
    data = np.concatenate(rates, 1)
    truth = v["y"][:, [2, 4], :2].reshape(len(data), -1) <= 16
    active = train[n:] & z["trio"] & z["paired"]
    return adjust(data, truth, active).reshape(-1, 2)


def predict(z, v, o, cv, wide):
    n = o["n"]
    a = o["row"]
    own = a >= n
    groups = o["grouped"]
    group_id = np.arange(len(groups)) // 2
    limit = np.r_[np.full(n, 16), z["deadline"]]
    individual = {}
    collective = {}

    def save(bank, name, ix, length, w):
        if name not in bank:
            bank[name] = np.full((length, w.shape[1]), np.nan)
        bank[name][ix] = w

    for train, test in zip(*cv, strict=True):
        tr = train[a] & ~own
        te = test[a] & own
        if not te.any():
            continue
        extra = [o["stale"], o["wrong"]] if wide else []
        learned = learn(o["bank"], o["y"], tr, te, o["limit"], extra)
        for name, w in zip(("all", "stale", "wrong")[: len(learned)], learned, strict=True):
            save(individual, name, te, len(a), w)
        q = learn(o["base"], o["y"], tr, te, o["limit"])[0]
        save(individual, "target", te, len(a), q)
        if wide:
            q = learn(o["blind"], o["y"], tr, te, o["limit"])[0]
            save(individual, "blind", te, len(a), q)
            local = train[a] & own
            q = learn(o["bank"], o["y"], local, te, o["limit"])[0]
            save(individual, "local", te, len(a), q)
        tr = train[group_id] & (group_id < n) & (groups[:, 0] > 0)
        te = test[group_id] & (group_id >= n) & (groups[:, 0] > 0)
        pooled = learn(groups, o["outcome"], tr, te, limit[group_id])[0]
        save(collective, "group", te, len(groups), pooled)
        old = prior(v, z, train)
        save(collective, "prior", te, len(groups), old[np.where(te)[0] - 2 * n])
    for name, val in individual.items():
        assert np.isfinite(val[own]).all()
        empty = np.ones((len(groups), val.shape[1]))
        np.multiply.at(empty, o["group"][own], 1 - val[own])
        collective[name] = 1 - empty
    return individual, collective


def unpack(o, z, indiv, coll):
    n = o["n"]
    own = o["row"] >= n
    a = o["row"][own] - n
    actor = o["actor"][own]
    count = len(z["r"])
    lag = np.full((count, 10), 999)
    lag[a, actor] = o["y"][own, 0]
    first = lag.min(1)
    leaders = (lag == first[:, None]) & (first[:, None] <= 16)
    leaders = leaders / leaders.sum(1, keepdims=True).clip(1)
    time = np.c_[first <= 4, (first > 4) & (first <= 8), (first > 8) & (first <= 16)]
    truth = leaders[:, :, None] * time[:, None, :]
    estimates = {}

    def allocate(v):
        surv = np.clip(1 - v, 1e-12, 1)
        burden = np.diff(-np.log(surv), axis=2, prepend=0)
        weights = burden / burden.sum(1, keepdims=True).clip(1e-12)
        incidence = np.diff(1 - surv.prod(1), axis=1, prepend=0)
        return weights * incidence[:, None, :], weights

    valid = o["outside"]
    for name, raw in indiv.items():
        full = np.zeros((count, 10, 3))
        full[a, actor] = raw[own, :3]
        main, weights = allocate(full)
        estimates[name] = main
        if name == "all":
            d = z["deadline"][:, None, None]
            linear = full[:, :, 2:3] * np.minimum(np.array([4, 8, 16]), d) / np.minimum(d, 16)
            estimates["flat_time"] = allocate(linear)[0]
            estimates["flat_name"] = (
                main.sum(1, keepdims=True) * valid[:, :, None] / valid.sum(1)[:, None, None].clip(1)
            )
            grouped = np.nan_to_num(coll["group"][2 * n :, :3]).reshape(count, 2, 3)
            mass = np.diff(1 - (1 - grouped).prod(1), axis=1, prepend=0)
            estimates["group"] = weights * mass[:, None, :]

    def score(v):
        def brier(ax):
            err = v - truth
            return (err.sum(ax) ** 2).sum(1) + (err.sum((1, 2))) ** 2

        return np.c_[brier(2), brier(1), ((v - truth) ** 2).sum((1, 2)) + (v.sum((1, 2)) - truth.sum((1, 2))) ** 2]

    losses = {key: score(v) for key, v in estimates.items()}
    return estimates["all"], truth, first, losses


def report(rows, z, o, split, indiv, coll):
    n = o["n"]
    q = np.flatnonzero(o["row"] >= n)
    g = np.flatnonzero((np.arange(len(o["grouped"])) >= 2 * n) & (o["grouped"][:, 0] > 0))
    names = ["shot4", "shot8", "shot16", "damage", "anchor", "elsewhere"]
    frame = z["frame"]
    for tag, idx, ix, y, x in (
        ("actor", q, o["row"][q] - n, o["y"][q], indiv),
        ("side", g, g // 2 - n, o["outcome"][g], coll),
    ):
        truth = np.c_[y[:, 0] <= 4, y[:, 0] <= 8, y <= 16]
        p = x["all"][idx]
        assert np.isfinite(p).all()
        for name, v in x.items():
            if name == "all":
                continue
            cols = [2, 4] if name == "prior" else list(range(6))
            summarize(
                rows,
                frame.iloc[ix],
                tag,
                split,
                "all",
                name + "_vs_all",
                [names[j] for j in cols],
                (v[idx] - truth[:, cols]) ** 2,
                (p[:, cols] - truth[:, cols]) ** 2,
            )
        if split == "strict":
            summarize(rows, frame.iloc[ix], tag, split, "calibration", "all", names, p, truth)
    prob, y, lag, loss = unpack(o, z, indiv, coll)
    a = np.flatnonzero(o["outside"].any(1))
    order = a[np.lexsort((z["t"][a], z["r"][a]))]
    first = order[np.unique(z["r"][order], return_index=True)[1]]
    for scope, idx in (("all", a), ("first", first)):
        for name, s in loss.items():
            if name != "all":
                summarize(
                    rows,
                    frame.iloc[idx],
                    "first_shot",
                    split,
                    scope,
                    name + "_vs_all",
                    ["actor", "time", "joint"],
                    s[idx],
                    loss["all"][idx],
                )
    if split != "strict":
        return
    p = prob.sum(2)
    who = p.argmax(1)
    high = p.max(1)
    take = order[high[order] >= 0.6]
    picked = take[np.unique(z["r"][take], return_index=True)[1]]
    ok = y[picked, who[picked]].sum(1) > 0
    rows.append(
        dict(
            panel="alarm",
            scope="first_crossing",
            split=split,
            design="all",
            endpoint="first",
            n=len(picked),
            one=high[picked].mean(),
            two=ok.mean(),
            hits=ok.sum(),
            rounds=len(first),
            median_s=np.median(lag[picked[ok]]) / 64,
        )
    )
    for sub in (picked[ok], picked[~ok]):
        if len(sub):
            i = sub[np.argmax(high[sub])]
            f = frame.iloc[i]
            m = q[(o["row"][q] == n + i) & (o["actor"][q] == who[i])][0]
            print(
                "example",
                f.series,
                f.demo,
                f["round"],
                z["t"][i],
                "K H R actor",
                *(slot(z[k][i]) for k in ("k", "h", "target")),
                slot(who[i]),
                round(high[i], 4),
                lag[i],
                o["y"][m],
                np.round(indiv["all"][m], 4),
                z["win"][i],
                flush=True,
            )


def main():
    d, z, r, v, o = setup()
    rows = []
    for split, cv in clocks(d, z, r):
        indiv, coll = predict(z, v, o, cv, split == "strict")
        report(rows, z, o, split, indiv, coll)
        print("done", split, flush=True)
    import pandas as pd

    pd.DataFrame(rows).to_csv(OUT / "aegirinecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
