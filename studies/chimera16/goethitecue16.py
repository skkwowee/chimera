"""Goethite. Does another opening predict a trade or an interruption?

Formal follow-up to an exploratory Braunite match in the same 83
development demos. Use the first sample zero to seven ticks after an
opposing firearm kill K on V. Compare two living teammates of V at
the very same reading. Let H be any other living teammate of K.
Both candidates must have no gunfire or opposing gun HP received in
16 ticks including now, no head or chest line with K, and no head,
chest or shoulder line with any H. Require at least one H. Project
all participants at the last 125 ms velocity for 125 and 375 ms,
clipped at static head and torso obstructions, retaining stance and
the smoke estimate. Exposure is a projected line in either direction
between the candidate and any H at either sample. No future inputs.

Match one exposed to one unexposed teammate per reading, minimizing
Euclidean distance over standardized differences. Use 450 units each
for ranges to K and nearest H, 15 units for 3D displacement over the
last 8 ticks and 40 degrees for crosshair error to K. Keep the closest
pair if every absolute difference fits its scale. Stable roster order
breaks ties. First keeps the earliest matched reading per round. Keep
repeats in All. These players necessarily share the round outcome.

Primary paired differences at first readings are interception (an H
gun-kills the candidate before any gun HP exchange with K) and trade
(the candidate gun-kills K). Events start strictly after the reading
and stop 96 ticks after the original kill or at round end. Other_first
is an earlier gun HP exchange with H in either direction, ties excluded.
No event counts as zero. Surviving traders remain alive for the next
96 ticks after their trade, or to round end if earlier. Timing splits
at 32 ticks after the reading, preserving all denominators.

The opposite and delayed strides use negated velocity or the previous
125 ms. Wrong cycles velocity within living teams. One-sided controls
freeze the other player. These rematch their own candidates. Tight
and Wide scale the calipers by .75 and 1.5. Additional checks compare
both behind projected cover from K, the same potential line to K,
the same nearest H, or similar displacement vectors. Match H roles
within one candidate to check whether the forecast identifies the
specific other opponent. All intervals resample entire series, keeping
matches and predictions fixed. Exploratory estimates, no adjustment
for selecting tests on this data. Spectator proxies only. Opportunity
and interruption can share causes. Neither player intent, perception
nor the effect of choosing a movement is identified.

Strict cross-fits hold out both teams, event and map. Teams allows
the map. Maps excludes map alone. Logistic baseline includes readiness,
earlier speed, radial and angular controls, recent line and resources,
and projections against K. Add two timing indicators for H openings.
Brier rows show reference loss minus fresh projection loss, average
within reading first. Residual rows subtract held probabilities before
pairing, not a causal adjustment. Alarm rows require a projected line,
use the first threshold crossing per round and highest probability at
that reading. Lead in seconds on hits. Examples selected after scoring.
Tick diagnostics check actual lines only where exact samples are
available from a previously observed anchor, keeping dead players and
ended rounds as negative. No future poses enter predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from braunitecue16 import OUT, cohort, degrees, expit, groups, labels, logistic, norm, rays, slot
from pyrolusitecue16 import TriangleMesh, clear, clouds, eye, history, obscured, rtcore_scene, window
from tidetail16 import intervals


def setup():
    d, z, y, _ = cohort()
    now, mid, old = z["x"].transpose(1, 0, 2, 3)
    slots = np.arange(10)
    live = now[:, :, 5] > 0
    a, r = np.where(live & (slots // 5 != z["killer"][:, None] // 5))
    k = z["killer"][a]
    m = labels(z, y, a, r)
    eligible = live[a] & (slots // 5 == k[:, None] // 5) & (slots != k[:, None])
    ix, h = np.where(eligible)
    u = a[ix]
    p = r[ix]
    current, paths = rays(z, u, h, p)
    h_now = np.zeros(len(a), bool)
    h_now[ix[current[:, :, 0].max(1) > 0]] = True
    quiet = (z["activity"][a, r, 0] >= 16) & (z["activity"][a, r, 2] >= 16)
    idle = ~z["seen"][a, 0, r, k] & ~z["seen"][a, 0, k, r]
    ok = eligible.any(1) & ~h_now & quiet & idle
    print("eligible", ok.sum(), "clocks", len(np.unique(a[ok])), flush=True)
    tags = {
        "fresh": "fresh",
        "delayed": "stale",
        "opposite": "reverse",
        "wrong": "wrong",
        "candidate": "rival_only",
        "helper": "killer_only",
    }
    extras = {}
    for name, key in tags.items():
        ar = np.zeros((len(a), 10, 2), bool)
        ar[ix, h] = paths[key][:, :, :, 0].max(1)
        extras[name] = ar
    del paths, current
    kc, kp = rays(z, a, k, r)
    kopen = kp["fresh"][:, :, :, 0].max((1, 2)) > 0
    khidden = kc[:, :, 0].max(1) == 0
    kalign = kp["fresh"][:, :, :, 2].max(2)
    vel = now[a, r, :3] - mid[a, r, :3]
    prev = mid[a, r, :3] - old[a, r, :3]
    gap = norm(now[a, k, :3] - now[a, r, :3])
    dist = norm(now[a, :, :3] - now[a, r, None, :3])
    nearest = np.where(eligible, dist, np.inf).argmin(1)
    close = np.where(eligible, dist, np.inf).min(1)
    # Reproduce original proximity inversion, with a finite sentinel
    # only on rows outside the eligibility mask.
    near = -600 * np.log(np.exp(-close / 600).astype(float).clip(1e-7))
    gaze = degrees(now)
    before = degrees(old)
    error = gaze[a, r, k]
    x = np.c_[gap / 450, near / 450, norm(vel) / 15, error / 40]
    shot = np.exp(-z["activity"][:, :, 0] / 16)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    step = norm(now[:, :, :3] - mid[:, :, :3])
    # Compact controls fit on all eligible candidates, before matching.
    toward = now[a, k, :3] - now[a, r, :3]
    radial = (vel * toward).sum(1) / gap.clip(1)
    near_vec = now[a, nearest, :3] - now[a, r, :3]
    radial_h = (vel * near_vec).sum(1) / norm(near_vec).clip(1)
    prior_line = (z["seen"][a, 1, :, r] | z["seen"][a, 1, r]) & eligible
    aligned = np.exp(-gaze / 15)
    cover = (aligned[a, :, r] * eligible).max(1)
    attack = (aligned[a, r] * eligible).max(1)
    baseline = np.c_[
        x,
        np.exp(-gap / 600),
        np.exp(-near / 600),
        k < 5,
        z["age"][a] / 8,
        z["frame"].seconds.to_numpy()[a] / 90,
        live[a].sum(1),
        eligible.sum(1),
        now[a, r, 5] / 100,
        now[a, r, 7] / 4500,
        now[a, k, 5] / 100,
        ready[a, r],
        now[a, r, 14] > 0,
        aligned[a, k, r],
        aligned[a, r, k],
        np.exp(-before[a, r, k] / 15),
        cover,
        attack,
        norm(prev) / 30,
        (vel * prev).sum(1) / (norm(vel) * norm(prev)).clip(1),
        step[a, k] / 30,
        step[a, nearest] / 30,
        radial / 30,
        radial_h / 30,
        prior_line.any(1),
        shot[a, nearest],
        kc[:, :, 0].max(1),
        kopen,
        kalign,
    ]
    features = dict(
        candidates=a,
        r=r,
        k=k,
        ok=ok,
        extras=extras,
        eligible=eligible,
        nearest=nearest,
        dist=dist,
        vel=vel,
        x=x,
        kopen=kopen,
        khidden=khidden,
        baseline=baseline,
        step=step,
        angles=gaze,
        prior_line=prior_line.any(1),
    )
    assert np.isfinite(baseline[ok]).all()
    return d, z, m, features


def pairs(z, f, kind="fresh", mode="standard"):
    a = f["candidates"]
    v = f["extras"][kind].any((1, 2))
    use = f["ok"].copy()
    if mode == "no_k":
        use &= ~f["kopen"] & f["khidden"]
    if mode == "clean":
        use &= ~f["prior_line"] & f["khidden"]
    keep = []
    for i, start, n in zip(*np.unique(a, return_index=True, return_counts=True), strict=True):
        ids = np.arange(start, start + n)
        on = ids[use[ids] & v[ids]]
        off = ids[use[ids] & ~v[ids]]
        if not len(on) or not len(off):
            continue
        u, w = np.meshgrid(on, off)
        u, w = u.ravel(), w.ravel()
        match = abs(f["x"][u] - f["x"][w])
        if mode == "same_k":
            match = np.c_[match, 10 * (f["kopen"][u] != f["kopen"][w])]
        if mode == "same_h":
            match = np.c_[match, 10 * (f["nearest"][u] != f["nearest"][w])]
        if mode == "movement":
            match = np.c_[match, norm(f["vel"][u] - f["vel"][w]) / 15]
        which = norm(match).argmin()
        keep.append((i, u[which], w[which], match[which].max()))
    out = np.array(keep)
    assert len(out)
    return out


def select(pair, cap=1):
    return pair[pair[:, 3] <= cap, :3].astype(int).T


def outcomes(z, m, f):
    # Interception requires a strict earlier gun death, not a shot or
    # merely damage by another player. Check the identity of that player.
    a = f["candidates"]
    r = f["r"]
    with np.load(OUT / "popfire-local.npz") as data:
        e = data["events"]
    pos, events = window(e, z["r"][a], z["tick"][a], 96)
    _, tick, src, dst, gun, kind, _ = events.T
    hit = (dst == r[pos]) & (gun == 1) & (kind == 1) & (tick == z["tick"][a[pos]] + m["intercepted"][pos])
    finisher = np.full(len(a), -1)
    finisher[pos[hit]] = src[hit]
    side = m["state"] == 2
    stop = m["intercepted"] < m["challenge"]
    assert (finisher[stop] >= 0).all()
    assert side[stop].all()
    m["finisher"] = finisher
    return dict(
        intercept=stop,
        trade=m["opponent"],
        other_first=side,
        killer_first=m["state"] == 1,
        safe_trade=m["survive"],
        counter=m["back"],
        other_early=side & (m["diverted"] <= 32),
        other_late=side & (m["diverted"] > 32),
        intercept_early=stop & (m["intercepted"] <= 32),
        intercept_late=stop & (m["intercepted"] > 32),
        trade_early=m["traded"] <= 32,
        trade_late=m["opponent"] & (m["traded"] > 32),
    )


def summarize(rows, z, idx, design, endpoint, left, right, panel="matched", split="pooled"):
    # endpoint order is column order. Series draws keep both members.
    assert len(idx) == len(left) == len(right)
    if not len(idx):
        return
    first = np.unique(z["r"][idx], return_index=True)[1]
    for scope, take in (("all", np.arange(len(idx))), ("first", first)):
        x = left[take].astype(float)
        y = right[take].astype(float)
        frame = z["frame"].iloc[idx[take]]
        if frame.series.nunique() < 3:
            continue
        ci = intervals(frame, np.ones(len(take)), x - y)
        for j, key in enumerate(endpoint):
            rows.append(
                dict(
                    panel=panel,
                    split=split,
                    design=design,
                    scope=scope,
                    endpoint=key,
                    n=len(x),
                    rounds=len(first),
                    exposed=x[:, j].mean(),
                    comparison=y[:, j].mean(),
                    difference=(x[:, j] - y[:, j]).mean(),
                    **{name: v[j] for name, v in ci.items()},
                )
            )


def compare(rows, z, f, m, labels):
    primary = pairs(z, f)
    idx, u, v = select(primary)
    take = np.unique(z["r"][idx], return_index=True)[1]
    assert len(idx) == 104 and len(take) == 100
    for key, x, y in (("intercept", 26, 4), ("trade", 14, 1)):
        assert labels[key][u[take]].sum() == x and labels[key][v[take]].sum() == y
    endpoints = list(labels)
    full = np.column_stack(list(labels.values()))
    summarize(rows, z, idx, "fresh", endpoints, full[u], full[v])
    shorter = endpoints[:4]

    def add(name, pair, cap=1):
        i, j, k = select(pair, cap)
        summarize(rows, z, i, name, shorter, full[j, :4], full[k, :4])

    for cap, name in ((0.75, "tight"), (1.5, "wide"), (1e6, "nearest")):
        add(name, primary, cap)
    for tag in ("same_k", "same_h", "movement", "clean", "no_k"):
        add(tag, pairs(z, f, mode=tag))
    for tag in f["extras"]:
        if tag != "fresh":
            add(tag, pairs(z, f, kind=tag))
    # On the original pairs check measured imbalance in displacement
    # and the candidate's estimated opening against K itself.
    fields = ["distance_k", "distance_h", "stride", "aim_error", "projected_k", "current_k_shoulder"]
    controls = np.c_[f["x"] * np.array([450, 450, 15, 40]), f["kopen"], ~f["khidden"]]
    summarize(rows, z, idx, "fresh", fields, controls[u], controls[v], "balance")
    # Name one H from the exposed candidate's first projected opening.
    # Break equal times by range, and compare this same opponent on both.
    h = nominated(f, u)
    observed = np.c_[labels["other_first"], labels["intercept"]]

    def at(j):
        valid = np.c_[m["cut"][j] == h, m["finisher"][j] == h]
        return np.c_[observed[j] & valid, observed[j] & ~valid]

    summarize(
        rows,
        z,
        idx,
        "named_h",
        ["same_first", "same_intercept", "different_first", "different_intercept"],
        at(u),
        at(v),
    )
    return idx, u, v


def nominated(f, idx):
    future = f["extras"]["fresh"][idx]
    time = np.where(future[:, :, 0], 0, np.where(future[:, :, 1], 1, np.inf))
    assert np.isfinite(time.min(1)).all()
    return (time * 1e6 + f["dist"][idx]).argmin(1)


def opponent_check(rows, z, f, m, labels):
    # Hold candidate identity fixed. Match a projected H with a second H
    # whose lines remain blocked. Outcomes compare the two opponent slots.
    a, r = f["candidates"], f["r"]
    active = f["extras"]["fresh"].any(2)
    keep = f["ok"] & active.any(1) & (f["eligible"] & ~active).any(1)
    records = []
    for j in np.flatnonzero(keep):
        h = np.flatnonzero(f["eligible"][j])
        x = np.c_[f["dist"][j, h] / 450, f["step"][a[j], h] / 15, f["angles"][a[j], h, r[j]] / 40]
        opened = active[j, h]
        on, off = np.meshgrid(np.flatnonzero(opened), np.flatnonzero(~opened))
        delta = abs(x[on] - x[off])
        p = norm(delta).argmin()
        records.append((j, h[on.ravel()[p]], h[off.ravel()[p]], delta.reshape(-1, 3)[p].max()))
    records = np.array(records)
    for cap, name in ((1.0, "fixed_player"), (1e6, "fixed_player_wide")):
        j, g, l = select(records, cap)

        def truth(h, j=j):
            return np.c_[
                labels["other_first"][j] & (m["cut"][j] == h), labels["intercept"][j] & (m["finisher"][j] == h)
            ]

        summarize(rows, z, a[j], name, ["same_first", "same_intercept"], truth(g), truth(l), "opponent")


def check_rays(frame, poses, players, others):
    # Same head, chest and shoulder geometry on recorded poses.
    # Smoke at these later clocks enters these diagnostics only.
    bank = clouds(frame)
    h = eye(poses)
    c = poses[:, :, :3].copy()
    c[:, :, 2] += 45 - 14 * poses[:, :, 11]
    live = poses[:, :, 5] > 0
    seen = np.zeros(len(players), bool)
    for name, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        member = idx[live[idx, players[idx]]]
        row, q = np.where(others[member] & live[member])
        pos = member[row]
        if len(pos):
            for p, t in ((players[pos], q), (q, players[pos])):
                start = h[pos, p]
                chest = c[pos, t]
                d = chest - start
                perp = np.c_[-d[:, 1], d[:, 0], np.zeros(len(d), "f")]
                perp *= 12 / norm(perp).clip(1)[:, None]
                for j, end in enumerate((chest, h[pos, t], chest + perp, chest - perp)):
                    opens = clear(scene, start, end) & ~obscured(bank, pos, start, end)
                    if j >= 2:
                        opens &= clear(scene, chest, end)
                    seen[pos[opens]] = True
        del mesh, scene, tri
    return seen


def future(rows, z, f, matched):
    # Check only exact offsets from anchors already observed at the
    # reading. A restored line requires both players alive. No late-
    # round or casualty filter. Missing samples are reported separately.
    b = history()
    idx, u, v = matched
    off = b["off"]
    i, j = np.where(
        (off[None, :] >= 0)
        & (off[None, :] <= 64)
        & (b["remaining"][:, None] > off)
        & (b["tick"][:, None] + off < b["plant"][:, None])
    )
    key = b["r"][i] * 10**7 + b["tick"][i] + off[j]
    clocks = z["r"][idx] * 10**7 + z["tick"][idx]
    for delay in (8, 24):
        match = np.isin(off[j] + delay, off)
        found, loc = np.unique(key[match], return_index=True)
        available = np.isin(clocks, found)
        # Users of the same reading share exact sampling availability.
        use = np.flatnonzero(available)
        sel = np.flatnonzero(match)[loc[np.searchsorted(found, clocks[use])]]
        pos = np.searchsorted(off, off[j[sel]] + delay)
        np.testing.assert_array_equal(off[pos], off[j[sel]] + delay)
        candidates = np.r_[u[use], v[use]]
        x = b["x"][i[sel], pos]
        frame = z["frame"].iloc[np.tile(idx[use], 2)].reset_index(drop=True)
        frame["seconds"] += delay / 64
        observed = check_rays(frame, np.concatenate([x, x]), f["r"][candidates], f["eligible"][candidates])
        left, right = np.split(observed, 2)
        summarize(rows, z, idx[use], f"tick_{delay}", ["actual_open"], left[:, None], right[:, None], "timing")
        # Timing comparison among matched projected-positive players only.
        t = f["extras"]["fresh"][u[use], :, 0 if delay == 8 else 1].any(1)
        print(
            "timing",
            delay,
            len(use),
            "any",
            left.sum(),
            right.sum(),
            "at exact forecast",
            t.sum(),
            (t & left).sum(),
            flush=True,
        )


def models(d, z, f, matched, labels, rows):
    a = f["candidates"]
    ids = np.flatnonzero(f["ok"])
    loc = a[ids]
    base = f["baseline"][ids].astype(float)
    outcomes = ("intercept", "trade", "other_first")
    y = np.column_stack([labels[k][ids] for k in outcomes]).astype(float)
    names = ("fresh", "wrong", "opposite", "delayed")
    extra = {k: f["extras"][k][ids].any(1).astype(float) for k in names}
    idx, u, v = matched
    lut = np.full(len(a), -1)
    lut[ids] = np.arange(len(ids))
    on = lut[u]
    off = lut[v]
    assert (on >= 0).all() and (off >= 0).all()
    for split, cv in groups(d, z):
        tags = names if split == "strict" else ("fresh",)
        pred = {k: np.full(y.shape, np.nan) for k in ("base", *tags)}
        for train, test in zip(*cv, strict=True):
            tr = train[loc]
            te = test[loc]
            mu = base[tr].mean(0)
            sd = base[tr].std(0).clip(0.025)
            x = np.c_[np.ones(len(y)), ((base - mu) / sd).clip(-5, 5)]
            subjects = x[tr]
            held = x[te]
            for j in range(y.shape[1]):
                label = y[tr, j]
                beta = logistic(subjects, label, penalty=100)
                pred["base"][te, j] = expit(held @ beta)
                for tag in tags:
                    # Exact refit of the same model with timing-specific indicators.
                    added = extra[tag]
                    train_extra = added[tr]
                    normed = ((added - train_extra.mean(0)) / train_extra.std(0).clip(0.025)).clip(-5, 5)
                    coef = logistic(np.c_[subjects, normed[tr]], label, start=beta, penalty=100)
                    pred[tag][te, j] = expit(held @ coef[:-2] + normed[te] @ coef[-2:])
        assert all(np.isfinite(v).all() for v in pred.values())
        for key in ("base", "fresh"):
            residual = y - pred[key]
            summarize(rows, z, idx, key, outcomes, residual[on], residual[off], "residual", split)
        # Evaluate all eligible candidates, weighting clocks equally.
        unique, group = np.unique(loc, return_inverse=True)
        n = np.bincount(group)

        def losses(p, n=n, group=group):
            return np.column_stack([np.bincount(group, v) / n for v in ((p - y) ** 2).T])

        risk = {k: losses(p) for k, p in pred.items()}
        for key in ("base", *tags[1:]):
            summarize(rows, z, unique, key, outcomes, risk[key], risk["fresh"], "brier", split)
        print(split, "base,full", risk["base"].mean(0), risk["fresh"].mean(0), flush=True)
        if split == "strict":
            strict = pred
    return ids, strict


def calls(rows, z, f, m, labels, model):
    ids, pred = model
    a = f["candidates"]
    r = f["r"]
    for j, (task, limit, when) in enumerate(
        (("intercept", 0.2, "intercepted"), ("trade", 0.2, "traded"), ("other_first", 0.5, "diverted"))
    ):
        prob = pred["fresh"][:, j]
        flag = f["extras"]["fresh"][ids].any((1, 2)) & (prob >= limit)
        active = np.flatnonzero(flag)
        order = active[np.lexsort((r[ids[active]], -prob[active], a[ids[active]]))]
        at = order[np.unique(z["r"][a[ids[order]]], return_index=True)[1]]
        take = ids[at]
        ok = labels[task][take]
        lead = m[when][take[ok]]
        if not len(lead):
            continue
        rows.append(
            dict(
                panel="alarm",
                design="fresh",
                split="strict",
                scope="first",
                endpoint=task,
                n=len(take),
                hit=ok.sum(),
                rounds=len(np.unique(z["r"][a[ids]])),
                estimate=prob[at].mean(),
                observed=ok.mean(),
                threshold=limit,
                median_lead=np.median(lead) / 64,
                lead32=(lead >= 32).sum(),
            )
        )
        print("calls", task, len(take), ok.sum(), prob[at].mean(), np.median(lead) / 64, flush=True)
        for mask in (ok, ~ok, ok & (m[when][take] >= 32)):
            if not mask.any():
                continue
            pool = at[mask]
            p = pool[prob[pool].argmax()]
            c = ids[p]
            i = a[c]
            h = nominated(f, np.array([c]))[0]
            row = z["frame"].iloc[i]
            print(
                "example",
                task,
                row.series,
                row.demo,
                row["round"],
                z["tick"][i],
                z["age"][i],
                "K,V,R,H,contact,lethal",
                slot(z["killer"][i]),
                slot(z["victim"][i]),
                slot(r[c]),
                slot(h),
                slot(m["cut"][c]),
                slot(m["finisher"][c]),
                "scores",
                np.round([pred["base"][p, j], prob[p]], 4),
                "events K H intercept trade",
                *(m[field][c] for field in ("challenge", "diverted", "intercepted", "traded")),
                flush=True,
            )


def main():
    d, z, m, f = setup()
    rows = []
    labels = outcomes(z, m, f)
    matched = compare(rows, z, f, m, labels)
    opponent_check(rows, z, f, m, labels)
    future(rows, z, f, matched)
    for row in rows:
        if row["scope"] == "first" and row["endpoint"] in ("trade", "intercept", "same_intercept", "actual_open"):
            print(
                row["design"],
                row["endpoint"],
                row["n"],
                np.round([row["exposed"], row["comparison"], row["series_low"], row["series_high"]], 4),
                flush=True,
            )
    model = models(d, z, f, matched, labels, rows)
    calls(rows, z, f, m, labels, model)
    pd.DataFrame(rows).to_csv(OUT / "goethitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
