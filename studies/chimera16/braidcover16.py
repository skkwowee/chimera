"""Prospective trade and responder forecasts from development preplant pauses.

For each possible first enemy firearm kill, forecast whether one of the
victim's four teammates kills that shooter with a firearm within 128 ticks.
A unique first kill must occur in ticks 1..320. A trade can occur after
the next scheduled pause. Retain rounds ending early and deaths elsewhere.
Tied first kills and posthumous kills count as no qualifying event. A
trader must survive the trade tick. These are timing and identity labels,
not evidence that a call or teammate action caused the trade.

Fit one conditional multinomial logit including a no-trade option in
training kills. Actual event identity is used only for supervision and
explicit conditional diagnostics. The prospective forecast integrates all
50 hypothetical opening directions under triggerjoint's strict timed
probabilities (which also include rare tied kills). A timing variant
fits early/late adjustments to training-fold coefficients and applies
both at every pause using only predicted time conditional on each pair.
Sound features test incremental predictive value given a frozen opening
model and helper's own firing. Steps are demo radius proxies, and gunfire
is an event rather than evidence a particular player heard the shot.
All refits exclude both teams, tournament and map. No
future poses are inputs. Bootstrap intervals resample series and events
holding fits fixed, and do not adjust for research selection.

Distance includes HP, current kit, recent helper firing, distance to
each player, and opening-pair sight. Angle adds the helper and shooter's
aim, possible sight, and recent contact. Wrong rotates that block over
living helpers. Stale changes only aim and sight by 0.5 seconds.
Motion adds projected clear lines and co-movement. Swapped rotates
these additions; reverse runs the velocity backwards. Timing is motion
with the early/late fit, with timed_distance as its matched baseline.
Conditional Brier5 includes four teammates and no trade. Name4 tests
their renormalized probabilities only on realized trades. Prospective
name11 and triple201 have one additional category for no trade. Gains
are reductions in summed Brier or increases in top-choice accuracy.
First alarms are chronological, once per round per rule.

"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from commitstrict16 import compare
from exactbridge16 import partners
from firstrike16 import I, J
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts
from scipy.special import softmax
from triggerrank16 import fit
from volleygrid16 import read

HELP = 5 * (J[:, None] // 5) + (J[:, None] + np.arange(1, 5)) % 5


def labels(d, t):
    # Check first kill identity against the exact death log. The return
    # clock extends a full two seconds even for a kill on the 320th tick.
    e = np.load(OUT / "popfire-local.npz")["events"]
    e = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    r = t["r"]
    n = len(d)
    deaths = np.full((n, 10), 999, int)
    who = np.full((n, 10), -1, int)
    gun = np.zeros((n, 10), bool)
    for (series, name), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{name}.npz")["rounds"]
        for rnd, part in d.iloc[ix].groupby("round").indices.items():
            k = ix[part]
            start, end = bounds[rnd - 1]
            cuts = start + d.seconds.to_numpy()[k] * 64
            a, b = np.searchsorted(e[:, 0], [k.min(), k.min() + 1])
            _, tick, src, dst, fire, *_ = e[a:b].T
            assert (tick <= end).all()
            delta = tick - cuts[:, None]
            u, v = np.where((delta > 0) & (delta <= 448))
            deaths[k[u], dst[v]] = delta[u, v]
            who[k[u], dst[v]] = src[v]
            gun[k[u], dst[v]] = (fire[v] > 0) & (src[v] >= 0) & (src[v] // 5 != dst[v] // 5)
    lead = t["lead"]
    eligible = (t["k"] >= 0) & (lead < t["time"])
    index = np.flatnonzero(eligible)
    key = t["k"].clip(min=0)
    i, j = I[key], J[key]
    np.testing.assert_array_equal(np.where(gun[r], deaths[r], 999).min(1).clip(max=321), lead)
    assert np.equal(who[r, j], i)[index].all()
    eligible &= deaths[r, i] > lead
    follow = deaths[r, i]
    responder = who[r, i]
    trade = eligible & (follow <= lead + 128) & gun[r, i] & (responder != j) & (deaths[r, responder] > follow)
    trader = np.where(trade, responder, -1)
    assert np.isin(trader[trade], np.arange(10)).all()
    print(
        "clocks,unique,trade,extended", len(r), eligible.sum(), trade.sum(), (trade & (follow > 320)).sum(), flush=True
    )
    return dict(eligible=eligible, k=key, trader=trader, trade=trade, follow=follow, lead=lead)


def inputs(h, t):
    r = t["r"]
    with np.load(OUT / "edgeboard-local.npz") as bank:
        np.testing.assert_array_equal(bank["r"], r)
        g = {k: bank[k] for k in ["state", "cue", "forward", "reverse", "side"]}
    pose = h[r, -1, :, :3]
    before = h[r, -2, :, :3]
    move = pose - before
    move *= np.minimum(1, 125 / np.linalg.norm(move, axis=2, keepdims=True).clip(min=1))
    g.update(live=h[r, -1, :, 5] > 0, pose=pose, move=move, old=before)
    with np.load(OUT / "pastview-local.npz") as f:
        g["old_see"] = f["possible"][r, -2][:, I, J]
        g["old_smoke"] = f["smoke"][r, -2][:, I, J]
    g["old_wall"] = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -2][:, I, J].any(2)
    events = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]
    seen = steps(h, r, events)
    g["recent"] = ((seen > 0) & (seen < 32)).any(1)
    g["earlier"] = (seen >= 32).any(1)
    with np.load(OUT / "triggerjoint-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        g["timed"] = f["timed"][:, :50]
        g["early"] = f["time"][:, :2].sum(1) / g["timed"].clip(min=1e-40)
    return g


def norm(x):
    return np.linalg.norm(x, axis=-1)


def design(g, rows, links):
    # rows and links are equally sized arrays of candidate openings.
    r = rows[:, None]
    i, j = I[links, None], J[links, None]
    helper = HELP[links]
    mask = g["live"][r, helper]
    line = 5 * helper + i % 5
    y = g["state"][r, links[:, None]]
    s = g["state"][r, line]
    c = g["cue"][r, line]
    ally = g["pose"][r, helper]
    target = g["pose"][r, i]
    victim = g["pose"][r, j]
    from_victim = np.exp(-norm(ally - victim) / 700)
    from_source = np.exp(-norm(ally - target) / 700)
    helper_count = mask.sum(1, keepdims=True)

    def stack(*features):
        return np.stack(np.broadcast_arrays(*features), axis=2).astype("f")

    basic = stack(
        np.ones_like(helper),
        helper_count / 4,
        i < 5,
        y[:, :, 0],
        y[:, :, 16],
        y[:, :, 17],
        y[:, :, 18],
        y[:, :, 19],
        y[:, :, 20],
        y[:, :, 21],
        y[:, :, 9],
        y[:, :, 10],
        s[:, :, 16],
        s[:, :, 18],
        s[:, :, 20],
        s[:, :, 24],
        c[:, :, 0],
        c[:, :, 2],
        from_victim,
        from_source,
        from_source**2,
        from_victim * from_source,
    )

    def current(a, b, see, back, wall, smoke):
        ready = s[:, :, 16]
        clear = wall * (1 - smoke)
        return stack(
            a,
            b,
            see,
            back,
            clear,
            clear * a,
            ready * a,
            ready * see,
            from_source * a,
            from_victim * see,
            from_victim * a,
            c[:, :, 6],
            c[:, :, 7],
        )

    face = current(s[:, :, 2], s[:, :, 3], s[:, :, 9], s[:, :, 10], s[:, :, 13], s[:, :, 15])
    stale = current(
        s[:, :, 7],
        s[:, :, 8],
        g["old_see"][r, line],
        g["old_see"][r, 5 * i + helper % 5],
        g["old_wall"][r, line],
        g["old_smoke"][r, line],
    )
    # Cycle helper orientation, lines and their interactions among
    # living helpers, preserving all distance-baseline features.
    perm = np.broadcast_to(np.arange(4), mask.shape).copy()
    for lag in (3, 2, 1):
        alt = (np.arange(4) + lag) % 4
        perm = np.where(mask[:, alt], alt, perm)
    wrong = face[np.arange(len(rows))[:, None], perm]

    def motion(sign):
        step = sign * g["move"][r, helper]
        step_i = sign * g["move"][r, i]
        step_j = sign * g["move"][r, j]
        projection = np.exp(-norm(ally + step - target - step_i) / 700)
        together = np.exp(-norm(ally + step - victim - step_j) / 700)
        approach = (projection - from_source) * 6
        path = g["forward" if sign == 1 else "reverse"][r, line]
        return stack(
            approach,
            together,
            approach * s[:, :, 2],
            path[:, :, 0],
            path[:, :, 1],
            path[:, :, 3],
            path[:, :, 5],
            path[:, :, 6],
            g["side"][r, line, 0],
            g["side"][r, line, 4],
        )

    shifted = motion(1)[np.arange(len(rows))[:, None], perm]
    # Binary step-reach from reconstructed enemy source to listener.
    # The control permutes these proxies while leaving each helper's
    # own position, firing, facing, pair history and movement intact.
    recent = g["recent"][r, i, helper]
    earlier = g["earlier"][r, i, helper]
    assert np.array_equal(recent | earlier, c[:, :, 9] > 0)

    def sound(recent, earlier):
        turn = s[:, :, 2] - s[:, :, 7]
        return stack(
            recent,
            earlier,
            c[:, :, 1],
            c[:, :, 3],
            turn * recent,
            turn * earlier,
            turn * c[:, :, 3],
            c[:, :, 3] * recent,
            recent * s[:, :, 9],
            recent * from_victim,
        )

    def permute(a):
        return a[np.arange(len(rows))[:, None], perm]

    # The fifth option is no qualifying response, with score fixed at zero.
    valid = np.c_[mask, np.ones(len(rows), bool)]

    def pack(*cols):
        x = np.concatenate([basic, *cols], axis=2)
        return np.pad(x, ((0, 0), (0, 1), (0, 0)))

    return valid, dict(
        distance=pack(),
        angle=pack(face),
        stale=pack(stale),
        wrong=pack(wrong),
        motion=pack(face, motion(1)),
        reverse=pack(face, motion(-1)),
        swapped=pack(face, shifted),
        sound=pack(face, motion(1), sound(recent, earlier)),
        misplaced=pack(face, motion(1), sound(permute(recent), permute(earlier))),
    )


def response(x, beta, valid, early):
    def law(b):
        score = np.einsum("ijk,ik->ij", x, b)
        return softmax(np.where(valid, score, -np.inf), axis=1)

    if beta.ndim == 2:
        return law(beta)
    return early[:, None] * law(beta[:, 0]) + (1 - early[:, None]) * law(beta[:, 1])


def run(d, g, t, b):
    r = t["r"]
    n = len(r)
    at = np.flatnonzero(b["eligible"])
    edge = b["k"][at]
    valid, mat = design(g, at, edge)
    truth = np.c_[HELP[edge] == b["trader"][at, None], ~b["trade"][at]]
    assert (truth.sum(1) == 1).all() and not (truth & ~valid).any()
    groups = list(partners(d, r, len(load_forecasts()[0]), "both", True))

    # Keep held coefficients to evaluate unseen opening identities later.
    def train(key):
        print("fit", key, flush=True)
        x = mat[key]
        coef = np.full((n, x.shape[2]), np.nan)
        for train, test in groups:
            obs = train[at]
            coef[test] = fit(x[obs], valid[obs], truth[obs])
        assert np.isfinite(coef).all()
        return key, coef

    with ThreadPoolExecutor(max_workers=2) as jobs:
        coefs = dict(jobs.map(train, mat))
    # Training outcomes identify timing strata; evaluation and
    # projection never select strata from observed delays.
    early = b["lead"][at] < 64
    for key, source in (("timing", "motion"), ("timed_distance", "distance")):
        x = mat[source]
        beta = np.zeros((n, 2, x.shape[2]))
        for train, test in groups:
            prior = coefs[source][np.flatnonzero(test)[0]]
            for piece, which in enumerate([early, ~early]):
                obs = train[at] & which
                beta[test, piece] = fit(x[obs], valid[obs], truth[obs], prior=prior)
        mat[key] = x
        coefs[key] = beta
    pred = {}
    for k, x in mat.items():
        p = response(x, coefs[k][at], valid, g["early"][at, edge])
        pred[k] = p
        acc = (HELP[edge, np.argmax(p[:, :4], axis=1)] == b["trader"][at]).sum()
        print(
            k,
            acc,
            ((truth - p) ** 2).sum(1).mean(),
            (p[:, 4] - truth[:, 4]).dot(p[:, 4] - truth[:, 4]) / len(at),
            flush=True,
        )
    return coefs, at, pred, truth


def project(g, t, coefs):
    timed = g["timed"]
    n = len(timed)
    row, edge = np.where(timed > 0)
    risk = {k: np.zeros((n, 50, 4), dtype="f") for k in coefs}
    for start in range(0, len(row), 16000):
        q = row[start : start + 16000]
        e = edge[start : start + 16000]
        valid, mat = design(g, q, e)
        assert (g["live"][q, I[e]] & g["live"][q, J[e]]).all()
        mat["timing"] = mat["motion"]
        mat["timed_distance"] = mat["distance"]
        for k, x in mat.items():
            law = response(x, coefs[k][q], valid, g["early"][q, e])
            risk[k][q, e] = law[:, :4] * timed[q, e, None]
    return risk


def evaluate(frame, t, g, b, at, truth, pred, risk):
    out = []
    n = len(frame)
    allrows = np.arange(n)
    tt = b["trade"]
    k = b["k"]
    who = b["trader"]
    correct = 4 * k + np.argmax(HELP[k] == who[:, None], axis=1)
    alive = g["live"][at[:, None], HELP[k[at]]]
    challenging = alive.sum(1) >= 2
    # For every opening there can be at most one qualifying responder.
    nearest = norm(g["pose"][at[:, None], HELP[k[at]]] - g["pose"][at, J[k[at]], None])
    near_id = HELP[k[at], np.where(alive, nearest, np.inf).argmin(1)]

    def record(group, metric, idx, tag, baseline, name, v, larger=False):
        u = v[baseline][idx].astype(float)
        p = v[name][idx].astype(float)
        delta = p - u if larger else u - p
        out.append(
            dict(
                group=group,
                metric=metric,
                scope=tag,
                base=baseline,
                model=name,
                n=len(idx),
                baseline=u.mean(),
                value=p.mean(),
                gain=delta.mean(),
                **compare(frame.iloc[idx], delta, np.full(len(idx), 1 / len(idx))),
            )
        )

    # Diagnostics with known opening. These are not available for advance calls.
    logs = {}
    for name, p in pred.items():
        choice = HELP[k[at], p[:, :4].argmax(1)]
        z = p[:, :4] / p[:, :4].sum(1, keepdims=True).clip(min=1e-20)
        logs[name] = dict(
            brier5=((truth - p) ** 2).sum(1),
            binary=(p[:, 4] - truth[:, 4]) ** 2,
            name4=((truth[:, :4] - z) ** 2).sum(1),
            top=(choice == who[at]),
        )

    def scatter(values):
        a = np.zeros(n)
        a[at] = values
        return a

    for metric in ["brier5", "binary", "name4", "top"]:
        v = {name: scatter(scores[metric]) for name, scores in logs.items()}
        only = metric in ("top", "name4")
        if metric == "top":
            v["nearest"] = scatter(near_id == who[at])
        for scope, subset in dict(
            all=at >= 0, choice=challenging, late=b["lead"][at] >= 64, early=b["lead"][at] < 64
        ).items():
            idx = at[subset & (tt[at] if only else True)]
            refs = ["distance", "angle", "reverse", "swapped"] if scope in ("all", "choice") else ["distance"]
            if metric == "top":
                refs += ["nearest"]
            for ref in refs:
                record("known_pair", metric, idx, scope, ref, "motion", v, metric == "top")
            if scope == "all":
                for ref, name in (
                    ("motion", "sound"),
                    ("misplaced", "sound"),
                    ("motion", "timing"),
                    ("timed_distance", "timing"),
                    ("distance", "timing"),
                ):
                    record("known_pair", metric, idx, scope, ref, name, v, metric == "top")
                for ref in ("distance", "wrong", "stale"):
                    record("known_pair", metric, idx, scope, ref, "angle", v, metric == "top")
    # Marginalise over the first kill before naming the responder.
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    seconds = frame.seconds.to_numpy()
    outcomes = {}
    for name, cube in risk.items():
        m = cube.reshape(n, -1).astype(float)
        total = m.sum(1)
        person = m @ np.eye(10)[HELP.ravel()]
        np.testing.assert_allclose(total, person.sum(1))
        assert np.all(person[~g["live"]] == 0)
        named = person.argmax(1)
        triple = m.argmax(1)
        binary = (total - tt) ** 2
        outcomes[name] = dict(
            binary=binary,
            name11=binary + (person**2).sum(1) + tt * (1 - 2 * person[allrows, who]),
            triple201=binary + (m**2).sum(1) + tt * (1 - 2 * m[allrows, correct]),
            name_hit=named == who,
            triple_hit=tt & (triple == correct),
        )
        if name not in ("distance", "motion", "timing", "timed_distance"):
            continue
        for task, score, hit, levels in [
            ("any", total, tt, [0.1, 0.15, 0.2]),
            ("name", person.max(1), named == who, [0.03, 0.05, 0.10, 0.15]),
            ("triple", m.max(1), tt & (triple == correct), [0.02, 0.05, 0.10]),
        ]:
            for cutoff in levels:
                u = np.flatnonzero(score >= cutoff)
                if not len(u):
                    continue
                u = u[np.lexsort((seconds[u], rd[u]))]
                take = u[~pd.Series(rd[u]).duplicated().to_numpy()]
                yes = take[hit[take]]
                out.append(
                    dict(
                        group="first_alarm",
                        metric=task,
                        model=name,
                        threshold=cutoff,
                        rounds=len(np.unique(rd)),
                        n=len(take),
                        expected=score[take].sum(),
                        hits=len(yes),
                        value=hit[take].mean(),
                        misidentified=(~hit[take] & tt[take]).sum(),
                        no_trade=(~tt[take]).sum(),
                        first1s=(b["lead"][yes] >= 64).sum(),
                        response1s=(b["follow"][yes] >= 64).sum(),
                        median_first=np.median(b["lead"][yes]) / 64 if len(yes) else np.nan,
                        median_response=np.median(b["follow"][yes]) / 64 if len(yes) else np.nan,
                    )
                )
                if name == "timing" and task == "triple" and len(yes) and cutoff == 0.05:
                    fast = yes[b["lead"][yes] >= 64]
                    a = fast[score[fast].argmax()] if len(fast) else yes[score[yes].argmax()]
                    print(
                        "Example",
                        cutoff,
                        frame.iloc[a][["series", "demo", "round", "seconds"]].tolist(),
                        I[k[a]],
                        J[k[a]],
                        who[a],
                        b["lead"][a],
                        b["follow"][a],
                        score[a],
                    )
    for metric in outcomes["motion"]:
        v = {name: scores[metric] for name, scores in outcomes.items()}
        conditional = metric.endswith("_hit")
        idx = np.flatnonzero(tt) if conditional else allrows
        for ref, name in (
            ("motion", "sound"),
            ("misplaced", "sound"),
            ("motion", "timing"),
            ("timed_distance", "timing"),
            ("distance", "timing"),
        ):
            record("advance", metric, idx, "trades" if conditional else "all", ref, name, v, conditional)
        for ref in ("distance", "angle", "reverse", "swapped"):
            record("advance", metric, idx, "trades" if conditional else "all", ref, "motion", v, conditional)
        for ref in ("distance", "wrong", "stale"):
            record("advance", metric, idx, "trades" if conditional else "all", ref, "angle", v, conditional)
    return pd.DataFrame(out)


def main():
    d, h = development()[:2]
    t = read()
    b = labels(d, t)
    g = inputs(h, t)
    coefs, at, pred, truth = run(d, g, t, b)
    risk = project(g, t, coefs)
    report = evaluate(d.iloc[t["r"]].reset_index(drop=True), t, g, b, at, truth, pred, risk)
    report.to_csv(OUT / "braidcover.csv", index=False, float_format="%.9g")
    print(
        report.query('base=="timed_distance" and scope in ("all","trades")')[
            ["group", "metric", "model", "n", "baseline", "value", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    print(
        report.query('model=="timing" and group=="first_alarm"')[
            ["metric", "threshold", "n", "expected", "hits", "first1s", "response1s"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
