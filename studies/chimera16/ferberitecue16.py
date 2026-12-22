"""Ferberite. Will a quiet teammate engage before the original shooter falls?

Development reanalysis. From the Pyrolusite kill reading (0..7 ticks
post-kill), also visit +16 and +32 ticks on separate eligible cohorts.
Require exact present and two preceding 8-tick poses from an already
observed anchor. Keep active preplant episodes with K (initial killer)
alive and a head or chest line in either direction between K and one
or more live rivals R, allowing for estimated smoke and static walls.
H is any other living teammate of K with no gunfire and no positive HP
damage dealt or received from 15 ticks before the kill through now. No
requirement about subsequent movement, survival or round duration.

For H the targets are gun damage to any named R before K suffers an
opposing gun death (cover), damage before K takes opposing gun damage
(early), and gun kill of R before K's gun death (finish). Events start
strictly after now and end at kill +128 ticks or round end. Ties fail
the before test. If K is never shot the ally still earns credit. The
line proxies neither prove a threat nor establish that an ally saw,
heard, deliberately helped, or saved anyone. Spectator analysis only.

Static includes resources, alignment, prior speed, approach along
the range vector and current lines and shoulders through smoke from
H to R. Fresh adds projected openings at 125 and 375 ms under the
Pyrolusite constant velocity probe. Stale, reversed and rotated
teammate velocity controls change only this probe. Killer_only moves H
and Rival_only moves R. Fit separate ridge logistic models for each
target. Pair includes damage in either direction before K falls. Average
Brier across H then across readings, positive differences favor Fresh.
Screened reports only helpers without any current line to any R. Refit
each landmark separately in addition to pooling all. Matched comparisons
use different helpers in the same reading with a single R, both fully
screened, one forecast opening and one staying blocked. Match distance,
aim error and speed. Movement adds a stride-vector caliper. Rematch
each control independently.

Name normalizes individual cover odds against a no-helper class and
scores the first helper. Stage predicts K's gun death and team win
conditioned on any cover during training and marginalizes over the
estimated first-helper probabilities on held examples. Oracle supplies
realized cover as hindsight. Direct predicts the outcomes outright.
Strict excludes both teams, event and map. Teams allows map. Maps
holds out map alone. First retains the earliest eligible reading per
round. Intervals use 10,000 whole-series resamples with held predictions
fixed. Overlapping samples, exploratory, no multiplicity adjustment.
Alarms select first threshold crossing per round, then highest scored
H at that reading. Nominate R by earliest projected line then smallest
present angular error and range. Lead in seconds on hits. No future
target information used to select the helper. After main scores, isolate
the source of stage changes by using Fresh probabilities only on
currently screened or visible helpers, retaining Static elsewhere.
Also substitute wrong, reversed, stale and one-sided forecasts in the
same downstream models. These controls share fitted prices.

"""

import numpy as np
import pandas as pd
from pyrolusitecue16 import norm, rays
from ramsdellitecue16 import (
    OUT,
    SLOTS,
    cohort,
    degrees,
    expit,
    groups,
    history,
    logistic,
    prefix,
    sight,
    slot,
    summarize,
    window,
)


def sample():
    d, init, _, _ = cohort()
    b = history()
    with np.load(OUT / "popfire-local.npz") as file:
        e = file["events"]
    off = b["off"]
    at = init["r"] * 10**7 + init["tick"]
    buckets = []
    for delay in (0, 16, 32):
        exact = (
            np.isin(off + delay, off)
            & np.isin(off + delay - 8, off)
            & np.isin(off + delay - 16, off)
            & (off >= 0)
            & (off <= 64)
        )
        a, j = np.where(
            exact & (b["tick"][:, None] + off + delay < b["plant"][:, None]) & (b["remaining"][:, None] > off + delay)
        )
        keys, idx = np.unique(b["r"][a] * 10**7 + b["tick"][a] + off[j], return_index=True)
        m = np.flatnonzero(np.isin(at, keys))
        p = idx[np.searchsorted(keys, at[m])]
        i = a[p]
        times = off[j[p], None] + delay - np.array([0, 8, 16])
        loc = np.searchsorted(off, times)
        np.testing.assert_array_equal(off[loc], times)
        x = b["x"][i[:, None], loc]
        k = init["killer"][m]
        live = x[:, 0, :, 5] > 0
        peers = (k[:, None] // 5 == SLOTS // 5) & (k[:, None] != SLOTS) & live
        now = init["tick"][m] + delay
        age = init["age"][m] + delay
        r = init["r"][m]
        ix, ev = window(e, r, now - 64, 64)
        _, tick, src, dst, gun, kind, dmg = ev.T
        recent = tick >= now[ix] - age[ix] - 15
        hp = recent & (kind == 0) & (dmg > 0)
        shot = recent & (kind == 2) & (gun == 1)
        start = (shot | hp) & (src >= 0)
        stop = hp & (dst >= 0)
        peers[ix[start], src[start]] = False
        peers[ix[stop], dst[stop]] = False
        valid = live[np.arange(len(x)), k] & peers.any(1) & (live & (k[:, None] // 5 != SLOTS // 5)).any(1)
        buckets.append((m[valid], x[valid], peers[valid], np.full(valid.sum(), delay)))
    m, x, quiet, lag = (np.concatenate(z) for z in zip(*buckets, strict=True))
    r = init["r"][m]
    now = init["tick"][m] + lag
    k = init["killer"][m]
    order = np.lexsort((lag, k, now, r))
    m, x, quiet, lag, r, now, k = (v[order] for v in (m, x, quiet, lag, r, now, k))
    frame = init["frame"].iloc[m].reset_index(drop=True)
    frame["seconds"] += lag / 64
    seen = sight(dict(cur=x[:, 0], live=x[:, 0, :, 5] > 0, frame=frame))
    i = np.arange(len(x))
    rivals = seen[i, k] | seen[i, :, k]
    use = np.flatnonzero(rivals.any(1))
    z = dict(
        r=r[use],
        x=x[use],
        quiet=quiet[use],
        delay=lag[use],
        tick=now[use],
        killer=k[use],
        rivals=rivals[use],
        victim=init["victim"][m[use]],
        age=init["age"][m[use]] + lag[use],
        frame=frame.iloc[use].reset_index(drop=True),
    )
    z.update(prefix(e, z["r"], z["tick"]))
    assert (z["activity"][:, :, :3].min(2)[z["quiet"]] >= np.repeat(z["age"] + 16, z["quiet"].sum(1))).all()
    print("clocks", np.unique(z["delay"], return_counts=True), z["quiet"].sum(), flush=True)
    return d, z, e


def outcomes(z, e):
    i, ev = window(e, z["r"], z["tick"], 128)
    _, tick, src, dst, gun, kind, dmg = ev.T
    k = z["killer"][i]
    dt = tick - z["tick"][i]
    valid = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (dt <= 128 - z["age"][i])
    gunhp = valid & (kind == 0) & (dmg > 0)
    dead = valid & (kind == 1)
    n = len(z["r"])

    def first(mask):
        out = np.full(n, 999)
        np.minimum.at(out, i[mask], dt[mask])
        return out

    def member(mask, actor):
        out = np.full((n, 10), 999)
        np.minimum.at(out, (i[mask], actor[mask]), dt[mask])
        return out

    loss = first(dead & (dst == k))
    hurt = first(gunhp & (dst == k))
    launch = z["quiet"][i, src] & z["rivals"][i, dst]
    incoming = z["quiet"][i, dst] & z["rivals"][i, src]
    impact = member(gunhp & launch, src)
    cash = member(dead & launch, src)
    reply = member(gunhp & incoming, dst)
    foe = np.full_like(impact, -1)
    hit = gunhp & launch & (dt == impact[i, src])
    foe[i[hit], src[hit]] = dst[hit]
    before = impact < loss[:, None]
    clear = impact < hurt[:, None]
    finish = cash < loss[:, None]
    pair = np.minimum(impact, reply) < loss[:, None]
    assert (before[finish]).all()
    assert before[clear].all()
    goal = np.where(before, impact, 999)
    unique = (goal == goal.min(1, keepdims=True)).sum(1) == 1
    best = before & (goal == goal.min(1, keepdims=True)) & unique[:, None]
    z.update(
        loss=loss,
        hurt=hurt,
        impact=impact,
        cash=cash,
        foe=foe,
        first=best,
        win=z["frame"].win.to_numpy() == (z["killer"] < 5),
    )
    labels = dict(cover=before, early=clear, finish=finish, pair=pair)
    print(
        "members",
        [(key, int(v.sum()), int(v.any(1).sum())) for key, v in labels.items()],
        "first",
        best.sum(),
        flush=True,
    )
    return labels


def features(z):
    x, mid, old = z["x"].transpose(1, 0, 2, 3)
    actor = z["killer"]
    a, h = np.where(z["quiet"])
    p, r = np.where(z["rivals"][a])
    u = a[p]
    s = h[p]
    k = actor[u]
    current, future = rays(z, u, s, r)
    now = degrees(x)
    prior = degrees(old)
    gap = norm(x[u, s, :3] - x[u, r, :3])
    near = norm(x[u, s, :3] - x[u, k, :3])
    threat = norm(x[u, r, :3] - x[u, k, :3])
    stride = x[:, :, :3] - mid[:, :, :3]
    speed = norm(stride)
    ahead = x[u, r, :3] - x[u, s, :3]
    radial = (stride[u, s] * ahead).sum(1) / gap.clip(1)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    burst = np.exp(-z["activity"][:, :, 0] / 12)
    close = np.exp(-gap / 600)
    danger = np.exp(-now[u, r, k] / 12)
    facing = np.exp(-now[u, s, r] / 12)

    # Pool all rivals with a live lane on the original shooter.
    def pool(v):
        out = np.full((len(h), v.shape[1]), -np.inf)
        np.maximum.at(out, p, v)
        assert np.isfinite(out).all()
        return out

    base = pool(
        np.c_[
            np.exp(-near / 600),
            close,
            np.exp(-threat / 600),
            radial / 30,
            speed[u, s] / 30,
            speed[u, r] / 30,
            speed[u, k] / 30,
            norm(mid[u, s, :3] - old[u, s, :3]) / 30,
            k < 5,
            z["delay"][u] / 32,
            z["age"][u] / 32,
            z["frame"].seconds.to_numpy()[u] / 90,
            x[u, s, 5] / 100,
            x[u, s, 7] / 4500,
            x[u, k, 5] / 100,
            x[u, r, 5] / 100,
            ready[u, s],
            ready[u, r],
            x[u, s, 14] > 0,
            burst[u, r],
            burst[u, k],
            danger,
            np.exp(-now[u, k, r] / 12),
            facing,
            np.exp(-now[u, r, s] / 12),
            np.exp(-prior[u, s, r] / 12),
            z["rivals"][u].sum(1),
            z["quiet"][u].sum(1),
            current.reshape(len(r), -1),
        ]
    )
    static = pool(current[:, :, 0]).max(1) > 0
    extras = {}
    for name, bank in future.items():
        proj = bank[:, :, :, 0].max(1)
        harm = bank[:, 1, :, 2].max(1)
        arrive = bank[:, 0, :, 2].max(1)
        reach = proj.max(1)
        extras[name] = pool(
            np.c_[proj, arrive, harm, reach * danger, reach * close, arrive * ready[u, s], reach * facing]
        )
    # Nominate the most aligned rival at the earliest available line.
    proj = future["fresh"][:, :, :, 0].max(1)
    earliest = np.where(current[:, :, 0].max(1) > 0, 0, np.where(proj[:, 0] > 0, 1, np.where(proj[:, 1] > 0, 2, 3)))
    order = np.lexsort((r, gap, now[u, s, r], earliest, p))
    chosen = order[np.unique(p[order], return_index=True)[1]]
    best = r[chosen]
    z.update(
        a=a,
        h=h,
        static=static,
        best=best,
        open=extras["fresh"][:, :2].max(1) > 0,
        speed=speed[a, h],
        dist=gap[chosen],
        error=now[a, h, best],
        vel=stride[a, h],
    )
    print("static,opens", static.sum(), (z["open"] & ~static).sum(), flush=True)
    return base, extras


TARGETS = ("cover", "early", "finish", "pair")


def contest(z, labels, base, extras, cv, rich):
    a, h = z["a"], z["h"]
    target = np.column_stack([labels[t][a, h] for t in TARGETS])
    names = ("fresh", "stale", "reverse", "wrong", "killer_only", "rival_only") if rich else ("fresh",)
    result = {k: np.full(target.shape, np.nan) for k in ("static", *names)}
    for train, test in zip(*cv, strict=True):
        tr, te = train[a], test[a]
        if not te.any():
            continue

        def scale(v, tr=tr):
            subset = v[tr]
            return ((v - subset.mean(0)) / subset.std(0).clip(0.025)).clip(-5, 5)

        x = np.c_[np.ones(len(base)), scale(base)]
        for name, p in result.items():
            full = x if name == "static" else np.c_[x, scale(extras[name])]
            fit, held = full[tr], full[te]
            for j in range(target.shape[1]):
                coef = logistic(fit, target[tr, j], penalty=70)
                p[te, j] = expit(held @ coef)
    return result, target


def episode(z, labels, base, extra, p, cv):
    a, h = z["a"], z["h"]
    k = z["killer"]
    n = len(k)
    x = z["x"][:, 0]
    live = x[:, :, 5] > 0
    team = k[:, None] // 5 == SLOTS // 5
    arr = [z["frame"].seconds.to_numpy() / 90, z["age"] / 40, k < 5, z["rivals"].sum(1), z["quiet"].sum(1)]
    for side in (team & live, ~team & live):
        arr.extend([side.sum(1), (side * x[:, :, 5]).sum(1) / 100, (side * x[:, :, 7]).sum(1) / 4500])

    def peak(values):
        v = np.full((n, values.shape[1]), -np.inf)
        np.maximum.at(v, a, values)
        return v

    common = np.c_[np.column_stack(arr), peak(base)]
    addon = peak(extra["fresh"])
    covered = labels["cover"].any(1)
    event = np.c_[z["loss"] < 999, z["win"]]
    # Aggregate separate candidate probabilities into odds for each
    # helper versus no event. More than one can help, so evaluate this
    # approximation against the first eligible helper and no event.
    assigned = {}
    for name in p:
        rate = p[name][:, 0].clip(1.0e-8, 1 - 1.0e-8)
        odds = np.zeros((n, 11))
        odds[a, h] = rate / (1 - rate)
        odds[:, -1] = 1
        assigned[name] = odds / odds.sum(1, keepdims=True)
    target = np.c_[z["first"], ~z["first"].any(1)]
    assert (target.sum(1) == 1).all()
    risk = {name: ((v - target) ** 2).sum(1)[:, None] for name, v in assigned.items()}
    q = {key: np.zeros((n, 2)) for key in ("direct", "oracle", *p)}
    for tr, te in zip(*cv, strict=True):

        def scale(v, tr=tr):
            ref = v[tr]
            return ((v - ref.mean(0)) / ref.std(0).clip(0.025)).clip(-5, 5)

        lower = np.c_[np.ones(n), scale(common)]
        extended = np.c_[lower, scale(addon)]
        for j in range(2):
            y = event[tr, j]
            q["direct"][te, j] = expit(extended[te] @ logistic(extended[tr], y, penalty=70))
            coef = logistic(np.c_[lower[tr], 6 * covered[tr]], y, penalty=70)
            logit = lower[te] @ coef[:-1]
            neg = expit(logit)
            pos = expit(logit + 6 * coef[-1])
            for name in ("oracle", *p):
                weight = covered[te] if name == "oracle" else 1 - assigned[name][te, -1]
                q[name][te, j] = neg + (pos - neg) * weight
    for name, values in q.items():
        risk[name + "_outcome"] = (values - event) ** 2
    return risk, assigned


def subsets(z):
    i = np.arange(len(z["r"]))
    first = np.unique(z["r"], return_index=True)[1]
    keep = {"all": i, "first": first, "repeat": np.setdiff1d(i, first)}
    for t in (0, 16, 32):
        keep["tick" + str(t)] = i[z["delay"] == t]
    return keep


def report(z, rows, p, target, split, screened=False):
    a = z["a"]
    active = ~z["static"] if screened else np.ones(len(a), bool)
    n = len(z["r"])
    counts = np.bincount(a[active], minlength=n)
    idx = np.flatnonzero(counts)
    frame = z["frame"]

    def aggregate(pred):
        loss = (pred[active] - target[active]) ** 2
        return np.column_stack([np.bincount(a[active], v, minlength=n) / counts.clip(1) for v in loss.T])

    loss = {k: aggregate(v) for k, v in p.items()}
    folds = subsets(z)
    if screened:
        folds["first"] = idx[np.unique(z["r"][idx], return_index=True)[1]]
        folds["repeat"] = np.setdiff1d(idx, folds["first"])
    for scope, eligible in folds.items():
        take = np.intersect1d(idx, eligible)
        if split != "strict" and scope not in ("all", "first"):
            continue
        panel = "screened" if screened else "all"
        for ref, risk in loss.items():
            if ref == "fresh" or (scope not in ("all", "first") and ref != "static"):
                continue
            summarize(
                rows, frame.iloc[take], panel, split, scope, ref + "_vs_fresh", TARGETS, risk[take], loss["fresh"][take]
            )
    print("risk", panel, split, {key: v[idx].mean(0).round(6).tolist() for key, v in loss.items()}, flush=True)


def model(d, z, y, base, ext, rows):
    for split, cv in groups(d, z):
        p, target = contest(z, y, base, ext, cv, split == "strict")
        assert all(np.isfinite(v).all() for v in p.values())
        report(z, rows, p, target, split)
        report(z, rows, p, target, split, True)
        p["screened_only"] = np.where(z["static"][:, None], p["static"], p["fresh"])
        p["visible_only"] = np.where(z["static"][:, None], p["fresh"], p["static"])
        risk, _ = episode(z, y, base, ext, p, cv)
        for scope, i in subsets(z).items():
            if split != "strict" and scope not in ("all", "first"):
                continue
            f = z["frame"].iloc[i]
            summarize(
                rows, f, "name", split, scope, "static_vs_fresh", ["first_role"], risk["static"][i], risk["fresh"][i]
            )
            for tag in ("direct", "oracle", *p):
                if tag == "fresh":
                    continue
                if scope not in ("all", "first") and tag not in ("direct", "static", "oracle"):
                    continue
                summarize(
                    rows,
                    f,
                    "stage",
                    split,
                    scope,
                    tag + "_vs_fresh",
                    ["lost", "win"],
                    risk[tag + "_outcome"][i],
                    risk["fresh_outcome"][i],
                )
        if split == "strict":
            primary = p
            for t in (0, 16, 32):
                use = z["delay"] == t
                bank, _ = contest(z, y, base, ext, tuple(v & use for v in cv), False)
                for subset, mask in (("refit", use[z["a"]]), ("refit_screened", use[z["a"]] & ~z["static"])):
                    active = z["a"][mask]
                    ix = np.unique(active)

                    def mean_loss(v, active=active, mask=mask, ix=ix, target=target):
                        loss = (v[mask] - target[mask]) ** 2
                        return np.column_stack([np.bincount(active, b)[ix] / np.bincount(active)[ix] for b in loss.T])

                    summarize(
                        rows,
                        z["frame"].iloc[ix],
                        subset,
                        "strict",
                        "tick" + str(t),
                        "static_vs_fresh",
                        TARGETS,
                        mean_loss(bank["static"]),
                        mean_loss(bank["fresh"]),
                    )
    return primary


def paired(z, y, xt, rows):
    # Pair within a single clock. Use the same rival by retaining only
    # readings with a single line from K. Both helpers are screened.
    a, h = z["a"], z["h"]
    blocked = ~z["static"] & (z["rivals"][a].sum(1) == 1)
    feature = np.c_[z["dist"] / 600, z["error"] / 50, z["speed"] / 18]
    outcomes = np.column_stack([y[t][a, h] for t in TARGETS])
    for mode in ("fresh", "tight", "movement", "wrong", "stale", "reverse"):
        mask = xt[mode if mode in xt else "fresh"][:, :2].max(1) > 0
        take = []
        for clock, start, n in zip(*np.unique(a, return_index=True, return_counts=True), strict=True):
            ix = np.arange(start, start + n)
            on = ix[blocked[ix] & mask[ix]]
            off = ix[blocked[ix] & ~mask[ix]]
            if not len(on) or not len(off):
                continue
            u, v = np.meshgrid(on, off)
            u, v = u.ravel(), v.ravel()
            diff = abs(feature[u] - feature[v])
            if mode == "movement":
                diff = np.c_[diff, norm(z["vel"][u] - z["vel"][v]) / 20]
            accept = (diff <= (0.75 if mode == "tight" else 1.0)).all(1)
            if not accept.any():
                continue
            where = np.where(accept, norm(diff), np.inf).argmin()
            take.append((clock, u[where], v[where]))
        if not take:
            continue
        i, u, v = np.array(take).T
        for scope, pick in (("all", np.arange(len(i))), ("first", np.unique(z["r"][i], return_index=True)[1])):
            summarize(
                rows,
                z["frame"].iloc[i[pick]],
                "paired",
                "pooled",
                scope,
                mode,
                TARGETS,
                outcomes[u[pick]],
                outcomes[v[pick]],
            )
        print("paired", mode, len(pick), outcomes[u[pick]].sum(0), outcomes[v[pick]].sum(0), flush=True)


def calls(z, y, p, rows):
    a, h = z["a"], z["h"]
    for mode, mask, limit in (("all", np.ones(len(a), bool), 0.25), ("screened", ~z["static"] & z["open"], 0.12)):
        prob = p["fresh"][:, 0]
        active = np.flatnonzero(mask & (prob >= limit))
        sort = active[np.lexsort((h[active], -prob[active], a[active]))]
        chosen = sort[np.unique(z["r"][a[sort]], return_index=True)[1]]
        hit = chosen[y["cover"][a[chosen], h[chosen]]]
        miss = chosen[~y["cover"][a[chosen], h[chosen]]]
        when = z["impact"][a, h]
        exact = z["foe"][a[hit], h[hit]] == z["best"][hit]
        lead = when[hit]
        rows.append(
            dict(
                panel="alarm",
                design=mode,
                scope="first",
                split="strict",
                endpoint="cover",
                one=prob[chosen].mean(),
                two=len(hit) / len(chosen),
                threshold=limit,
                n=len(chosen),
                hits=len(hit),
                exact=exact.sum(),
                rounds=len(np.unique(z["r"])),
                median_s=np.median(lead) / 64,
                lead32=(lead >= 32).sum(),
                early=y["early"][a[hit], h[hit]].sum(),
                finish=y["finish"][a[hit], h[hit]].sum(),
            )
        )
        print("alarm", mode, len(chosen), len(hit), exact.sum(), prob[chosen].mean(), np.median(lead) / 64, flush=True)
        for pool in (hit, miss, hit[lead >= 32]):
            if not len(pool):
                continue
            q = pool[(prob[pool] - p["static"][pool, 0]).argmax()]
            i = a[q]
            g = h[q]
            frame = z["frame"].iloc[i]
            print(
                "example",
                mode,
                frame.series,
                frame.demo,
                frame["round"],
                z["tick"][i],
                z["age"][i],
                "K V H R actual",
                *[slot(pos) for pos in (z["killer"][i], z["victim"][i], g, z["best"][q], z["foe"][i, g])],
                "old fresh",
                np.round([p["static"][q, 0], prob[q]], 4),
                "hp,frag,hurt,loss,won",
                when[q],
                z["cash"][i, g],
                z["hurt"][i],
                z["loss"][i],
                z["win"][i],
                flush=True,
            )


def main():
    d, z, e = sample()
    y = outcomes(z, e)
    base, ext = features(z)
    rows = []
    paired(z, y, ext, rows)
    p = model(d, z, y, base, ext, rows)
    calls(z, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "ferberitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
