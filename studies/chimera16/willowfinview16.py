"""Willowfin. Can a quiet teammate hit the assailant while the victim lives?

Development only. Use the same fresh preplant injury clocks as Viburnum,
with 2 to 4 living teammates without a firearm shot for the last half
second or estimated screen contact at impact. No prediction uses the
attacker identity, unseen positions, later actions or known time to death.
Inputs include public roster changes, team telemetry and shared estimates
of screen and sound activity from Vale. Anonymous step and shot radii of
1100 and 2000 units are replay approximations, not proof of perception.

Primary forecast at injury for anyone in this group dealing gun HP to
the original assailant before victim death by +192 ticks or round end.
Compare direct ridge with the product of the chance of any counterhit
and the probability that the victim is still alive then, fitted among
training counterhits only. Counterhits after death, gun kills and joint
survival are separate outcomes. Neither an intent to rescue nor the
effect of intervention is identified. All endpoints keep short rounds.

Answer is a helper firearm hit on the initial source. Help is an answer
before victim death, Joint requires that both that helper and victim
survive. Clean adds no earlier or tied gun injury or death to the helper.
Lead requires the first answer at least 64 ticks after the forecast.
Quietlead also rules out earlier shots, opposing gun HP and deaths in
the helper group before +64. Kill is an eligible helper gun kill of that
source. Stop requires it before victim death. Trade requires that source
to have killed the victim with a gun and then die to a helper gun in
the next 128 ticks, all within the original window. After means the
first answer strictly follows victim death.

All models exclude both teams, event and map. Input variants inherit
Viburnum controls. Step includes anonymous gun and step proxies. Ray
estimates coverage of hypothetical bearings on the static map, ignoring
smoke and flash occlusion in those probes. No current rival locations
are probed. Log and Risk use direct and factored logistic regression.
Burst adds friendly HP thresholds and victim motion over 0.25 seconds.
Lag shifts that motion back another quarter second. Single and Chain pool
individual probabilities assuming independence. Choice selects the
highest Chain score or the nearest member, with ties by ascending slot.
Alerts take the first threshold crossing across both sides in a round.
Lag is median time to event in seconds on hits. Call and triage intervals
estimate observed minus predicted rates, with triage evaluated on Help.
All intervals are pointwise series bootstrap with fits fixed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarviewlink16 import conditional
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from viburnumview16 import build, first, pool
from zephyrview16 import eye, gaze, unit


def truth(t, z):
    e = t["e"]
    g = t["g"]
    r = t["r"]
    tick = t["tick"]
    j = t["j"]
    src = z["i"][e]
    i = t["i"]
    assert (j // 5 != src // 5).all()
    with np.load(OUT / "valeview-events-local.npz") as f:

        def tag(r, t, j):
            return (r.astype(np.int64) * 10000000 + t) * 10 + j

        key = tag(f["r"], f["tick"], f["j"])
        order = key.argsort()
        ix = order[np.searchsorted(key[order], tag(r, tick, j))]
        np.testing.assert_array_equal(key[ix], tag(r, tick, j))
        outgoing = f["outgoing"][ix[g], i]
        hit = f["answer"][ix[g], i]
        death = f["death"][ix[g], i]
        down = f["death"][ix, j]
        harm = f["lag"][ix[g], i]
        fire = f["fire"][ix[g], i]
        np.testing.assert_array_equal(down, t["ally_dead"])
    # First opposing gun death of original attacker, if any.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 5] == 1) & (raw[:, 4] == 1) & (raw[:, 2] >= 0) & (raw[:, 3] >= 0)]
    rk = raw[:, 0] * 100 + raw[:, 2] * 10 + raw[:, 3]
    assert len(np.unique(rk)) == len(rk)
    sort = rk.argsort()
    target = r[g] * 100 + i * 10 + src[g]
    match = sort[np.searchsorted(rk[sort], target).clip(max=len(sort) - 1)]
    delta = raw[match, 1] - tick[g]
    kill = np.where((rk[match] == target) & (delta > 0) & (delta <= 192), delta, 999)
    assert (kill >= hit).all()
    t.update(kill=kill)
    stay = down[g] > 192
    safe = death > 192

    def earliest(v):
        return np.where(t["ok"], v[t["table"]], 999).min(1)

    answer = earliest(hit)
    fallen = earliest(kill)
    live = answer < down
    both = earliest(np.where(safe & stay, hit, 999))
    comeback = np.where((answer > down) & (answer <= 192), answer, 999)
    corpse = r * 100 + src * 10 + j
    dx = sort[np.searchsorted(rk[sort], corpse).clip(max=len(sort) - 1)]
    true_killer = (rk[dx] == corpse) & (raw[dx, 1] - tick == down) & (down <= 192)
    trade = np.where(true_killer & (fallen > down) & (fallen - down <= 128) & (fallen <= 192), fallen, 999)
    t.update(true_killer=true_killer)
    assert ((trade <= 192) <= (answer <= 192)).all()
    early = earliest(np.minimum.reduce([harm, death, fire, hit, outgoing]))
    clean = earliest(np.where((hit < np.minimum(harm, death)) & (hit < down[g]), hit, 999))
    when = dict(
        answer=answer,
        help=np.where(live, answer, 999),
        joint=both,
        kill=fallen,
        trade=trade,
        after=comeback,
        clean=clean,
        stop=np.where(fallen < down, fallen, 999),
        lead=np.where(live & (answer >= 64), answer, 999),
        quietlead=np.where(live & (early >= 64), answer, 999),
    )
    y = {k: v <= 192 for k, v in when.items()}
    y.update(victim=down > 192, shot=earliest(fire) <= 192, firelive=earliest(fire) < down)
    t.update(hit=hit, death=death, fire=fire, when=when)
    return y


def fan(d, t, z):
    """Sample plausible horizontal threat bearings around a teammate.

    Use static clear rays from the victim and from each candidate to
    the same hypothesized location. Compare current facing with stale
    facing, a different helper's facing and mismatched bearings
    (a deterministic half-turn). No live enemy locations are consulted.
    """
    e = t["e"]
    g = t["g"]
    teammate = z["x"][e, 5, t["j"]]
    v = eye(teammate)
    angles = np.deg2rad(teammate[:, 3, None] + np.arange(-180, 180, 15))
    probe = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=2)
    probe = v[:, None, None] + probe[:, :, None] * np.array([180, 400, 800, 1400])[None, None, :, None]
    probe = probe.reshape(len(e), -1, 3)
    count = len(t["i"])

    def traced(scene, o, b):
        a = np.broadcast_to(o[:, None], b.shape).reshape(-1, 3)
        return clear(scene, a, b.reshape(-1, 3)).reshape(len(o), -1)

    visible = np.zeros(probe.shape[:2], bool)
    screen = np.zeros((count, probe.shape[1]), bool)
    for arena, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        visible[ix] = traced(scene, v[ix], probe[ix])
        idx = np.flatnonzero(np.isin(g, ix))
        screen[idx] = traced(scene, t["now"][idx], probe[g[idx]])
        del mesh, scene, tri
    toward = unit(probe[g] - t["now"][:, None])
    assert np.allclose(np.linalg.norm(toward, axis=2), 1, atol=0.001)
    slot = np.arange(len(g)) - t["a"][g]
    alt = t["table"][g, (slot + 1) % t["n"][g]]
    current = t["heading"]
    stale = gaze(z["x"][e[g], 1, t["i"]])
    turn = np.roll(visible, 48, axis=1)
    weights = np.tile(
        np.repeat(np.exp(2 * (np.cos(np.arange(-180, 180, 15) * np.pi / 180) - 1)), 4)[None, :], (len(e), 1)
    )

    def cover(head, bearing):
        aim = (toward * head[:, None]).sum(2)
        dual = screen & bearing[g]
        tight = dual & (aim > 0.95)
        aligned = tight & t["ready"][:, None]

        def rate(x):
            return x.mean(1)

        def frac(x):
            return (x * weights[g]).sum(1) / weights[g].sum(1)

        def best(x):
            return np.where(x, aim, -1).max(1)

        both = aligned[t["table"]] & t["ok"][:, :, None]
        total = both.sum(1)
        return np.c_[
            rate(dual),
            rate(screen),
            rate(tight),
            rate(aligned),
            rate(bearing[g]),
            best(dual),
            frac(dual),
            frac(aligned),
            frac(tight),
            frac(screen),
            tight.any(1),
            aligned.any(1),
            best(dual & (weights[g] > 0.5)),
            (dual & (weights[g] > 0.5)).any(1),
            rate(total > 0)[g],
            rate(total > 1)[g],
            (total.max(1) > 1)[g],
            (total.max(1) > 0)[g],
            rate((total > 0) & (weights > 0.5))[g],
            rate((total > 1) & (weights > 0.5))[g],
        ]

    return dict(
        ray=cover(current, visible),
        stale=cover(stale, visible),
        peer=cover(current[alt], visible),
        rotate=cover(current, turn),
    )


def rare(d, t, y, x, specs, z, scores):
    from exactbridge16 import partners
    from sklearn.linear_model import LogisticRegression

    r = t["r"]
    e = t["e"]
    j = t["j"]
    now = z["x"][e, 5, j]
    before = z["x"][e, 2, j]
    older = z["x"][e, 1, j]

    def motion(first, last):
        delta = last[:, :3] - first[:, :3]
        speed = np.linalg.norm(delta, axis=1) / 60
        aim = (gaze(first) * gaze(last)).sum(1)
        projection = (gaze(last) * delta).sum(1) / 60
        return np.c_[
            aim,
            aim < 0.95,
            speed,
            speed < 0.2,
            projection,
            np.sqrt((speed**2 - projection**2).clip(min=0)),
            last[:, 11] - first[:, 11],
            last[:, 9] > 0,
            last[:, 10] > 0,
            last[:, 14] > 0,
        ]

    summary = np.c_[
        now[:, 5] / 100,
        (before[:, 5] - now[:, 5]) / 100,
        now[:, 5] <= 30,
        now[:, 5] <= 60,
        (before[:, 5] - now[:, 5]) > 50,
        now[:, 8] <= 0,
    ]

    # Logistic models use equal penalties for each pooled column.
    def design(key):
        a = pool(x[:, specs[key]], t)
        return a

    base = design("base")
    cue = design("step")
    ray = design("ray")
    matrices = dict(
        base=base,
        step=cue,
        ray=ray,
        burst=np.c_[cue, summary, motion(before, now)],
        lag=np.c_[cue, summary, motion(older, before)],
    )
    probes = {
        "base": ["help", "answer", "trade"],
        "step": ["help", "answer", "trade"],
        "ray": ["help", "answer", "trade"],
        "burst": ["help", "answer", "trade"],
        "lag": ["help", "answer", "trade"],
    }
    for key in matrices:
        scores["log_" + key] = {task: np.zeros(len(r)) for task in probes[key]}
        scores["risk_" + key] = {task: np.zeros(len(r)) for task in probes[key] if task != "answer" and key == "step"}
    for train, test in partners(d, r, 0, "both", True):
        for key, design_matrix in matrices.items():
            model = LogisticRegression(C=0.08, max_iter=150, tol=0.0004)
            a, b = design_matrix[train], design_matrix[test]
            for task in probes[key]:
                model.fit(a, y[task][train])
                scores["log_" + key][task][test] = model.predict_proba(b)[:, 1]
            m = y["answer"][train]
            for task in ["help", "trade"] if key == "step" else []:
                model.fit(a[m], y[task][train][m])
                scores["risk_" + key][task][test] = model.predict_proba(b)[:, 1] * scores["log_" + key]["answer"][test]


def alerts(d, t, p, y, out):
    r = t["r"]
    winner = t["win"]
    allround = len(np.unique(r))
    hit = t["hit"]
    down = t["ally_dead"]
    timing = t["when"]

    def ordinal(rows):
        return hit[rows] < down

    pick = ordinal(t["pick"])
    nearest = ordinal(t["nearest"])
    for task, levels in dict(
        help=[0.075, 0.10, 0.15, 0.20], answer=[0.35, 0.45, 0.55], trade=[0.15, 0.20, 0.25]
    ).items():
        for model in ["direct_step", "factor_step", "chain_ray", "log_base", "log_step", "risk_step", "log_burst"]:
            if task not in p[model]:
                continue
            scores = p[model][task]
            for value in levels:
                idx = first(t, scores, scores >= value)
                if len(idx) < 20:
                    continue
                flag = y[task][idx]
                tick = timing[task][idx][flag]
                ci = bootstrap(d, r[idx])
                out.append(
                    dict(
                        scope="calls",
                        model=model,
                        task=task,
                        cut=value,
                        n=len(idx),
                        events=flag.sum(),
                        rounds=allround,
                        possible=len(np.unique(r[y[task]])),
                        false=(~flag).sum(),
                        rate=flag.mean(),
                        predicted=scores[idx].mean(),
                        lag=np.median(tick) / 64 if len(tick) else np.nan,
                        delayed=(tick >= 64).sum(),
                        respond=y["answer"][idx].sum(),
                        before=y["help"][idx].sum(),
                        killed=y["stop"][idx].sum(),
                        joint=y["joint"][idx].sum(),
                        later=y["after"][idx].sum(),
                        traded=y["trade"][idx].sum(),
                        lead=y["lead"][idx].sum(),
                        clean_lead=y["quietlead"][idx].sum(),
                        choice=pick[idx].sum(),
                        near=nearest[idx].sum(),
                        won=winner[idx].mean(),
                        **ci(flag - scores[idx]),
                    )
                )
                if model == "log_step" and task == "help" and value == 0.10:
                    for category, mask in [
                        ("clean", y["joint"] & y["quietlead"]),
                        ("trade", y["trade"] & y["after"]),
                        ("miss", ~y["answer"]),
                    ]:
                        rows = idx[mask[idx]]
                        if not len(rows):
                            continue
                        q = rows[scores[rows].argmax()]
                        group = t["table"][q, t["ok"][q]]
                        print(
                            category,
                            "r,e,tick,j",
                            r[q],
                            t["e"][q],
                            t["tick"][q],
                            t["j"][q],
                            "score",
                            scores[q],
                            "injured death",
                            down[q],
                            "won",
                            winner[q],
                            "slot",
                            t["i"][group],
                            "shot",
                            t["fire"][group],
                            "answer",
                            hit[group],
                            "kill",
                            t["kill"][group],
                            "death",
                            t["death"][group],
                            "selected",
                            t["i"][t["pick"][q]],
                            "nearest",
                            t["i"][t["nearest"][q]],
                        )
    for tag, idx in dict(all=np.arange(len(r)), first=first(t, np.zeros(len(r)), r >= 0)).items():
        ci = bootstrap(d, r[idx])
        out.append(
            dict(
                scope="choice_" + tag,
                task="help",
                model="chain_ray",
                ref="nearest",
                n=len(idx),
                events=y["help"][idx].sum(),
                choice=pick[idx].sum(),
                near=nearest[idx].sum(),
                **ci(pick[idx].astype(float) - nearest[idx]),
            )
        )


def triage(d, t, p, y, out):
    """Forecast the relative chance of answering in time at a common pause.

    Select at most one qualifying pause in each round, using estimated
    chance of any answer alone. Split calls by estimated probability of
    a still-living teammate given an answer. Neither split requires an
    actual reply or a future death. Conditional fractions among observed
    answers are separately marked as retrospective.
    """
    r = t["r"]
    answer = p["log_step"]["answer"]
    live = p["risk_step"]["help"] / answer.clip(min=1e-9)
    for threshold in [0.25, 0.35]:
        chosen = first(t, answer, answer >= threshold)
        for name, mask in dict(
            low=live < 0.2, mid=(live >= 0.2) & (live < 0.4), high=live >= 0.4, all=live >= 0
        ).items():
            idx = chosen[mask[chosen]]
            if len(idx) < 15:
                continue
            yes = idx[y["answer"][idx]]
            replies = t["when"]["answer"][yes]
            out.append(
                dict(
                    scope="triage",
                    model="risk_step",
                    task=name,
                    cut=threshold,
                    n=len(idx),
                    events=len(yes),
                    rate=y["answer"][idx].mean(),
                    predicted=answer[idx].mean(),
                    before=y["help"][idx].sum(),
                    joint=y["joint"][idx].sum(),
                    killed=y["stop"][idx].sum(),
                    later=y["after"][idx].sum(),
                    traded=y["trade"][idx].sum(),
                    lead=y["lead"][idx].sum(),
                    won=t["win"][idx].mean(),
                    lag=np.median(replies) / 64 if len(replies) else np.nan,
                    given_hit=y["help"][yes].mean() if len(yes) else np.nan,
                    expected_given_hit=live[yes].mean() if len(yes) else np.nan,
                    **bootstrap(d, r[idx])(y["help"][idx] - p["risk_step"]["help"][idx]),
                )
            )
        if threshold == 0.25:
            low = live[chosen] < 0.2
            high = live[chosen] >= 0.4
            codes = pd.factorize(d.series.iloc[r[chosen]])[0]
            n = codes.max() + 1
            draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
            for task in ["help", "joint", "answer", "trade", "victim", "win"]:
                events = (t if task == "win" else y)[task][chosen]

                def frac(mask, draws=draws, codes=codes, events=events):
                    return (draws @ np.bincount(codes, mask * events)) / (draws @ np.bincount(codes, mask)).clip(min=1)

                left, right = np.quantile(frac(high) - frac(low), [0.025, 0.975])
                out.append(
                    dict(
                        scope="high_minus_low",
                        model="risk_step",
                        task=task,
                        cut=threshold,
                        n=high.sum() + low.sum(),
                        events=events[high | low].sum(),
                        rate=events[high].mean(),
                        other_rate=events[low].mean(),
                        gain=events[high].mean() - events[low].mean(),
                        series=n,
                        low=left,
                        high=right,
                    )
                )


def predict(d, t, x, specs, y, z):
    r = t["r"]
    g = t["g"]
    steps = specs["step"]
    for k, v in fan(d, t, z).items():
        ids = np.arange(x.shape[1], x.shape[1] + v.shape[1])
        specs[k] = np.r_[steps, ids]
        x = np.c_[x, v]
    targets = ["help", "joint", "after", "kill", "stop", "trade", "clean", "lead", "quietlead"]

    def product(design, forms):
        direct = fit(d, r, design, np.column_stack(list(y.values())), forms)
        member = y["answer"]
        cond = conditional(d, r, design, forms, np.column_stack([y[k] for k in targets]), member, list(forms))
        result = {}
        for key in forms:
            scores = dict(zip(y, direct[key].T, strict=True))
            result["direct_" + key] = scores
            result["factor_" + key] = dict(zip(targets, cond[key].T * scores["answer"], strict=True))
        return result

    forms = {k: np.r_[v, v + x.shape[1]] for k, v in specs.items()}
    scores = product(pool(x, t), forms)
    # Alternative pooling of independent personal hit risks.
    personal = t["hit"] < t["ally_dead"][g]
    direct = fit(d, r[g], x, np.c_[personal, t["hit"] <= 192], specs)
    alive = conditional(d, r[g], x, specs, personal[:, None], t["hit"] <= 192, ["step", "ray"])
    for k in alive:
        for method, val in [("single", direct[k][:, 0]), ("chain", direct[k][:, 1] * alive[k][:, 0])]:
            scores[method + "_" + k] = dict(help=1 - (1 - val[t["table"]] * t["ok"]).prod(1))

    def picked(values):
        a = np.where(t["ok"], values[t["table"]], -np.inf)
        return t["table"][np.arange(len(a)), a.argmax(1)]

    t.update(pick=picked(direct["ray"][:, 1] * alive["ray"][:, 0]), nearest=picked(-t["gap"]))
    rare(d, t, y, x, specs, z, scores)
    return scores


def assess(d, t, y, p):
    out = []
    r = t["r"]
    full = np.arange(len(r))
    once = first(t, np.zeros(len(r)), r >= 0)
    for name, ix in dict(all=full, first=once, full=np.flatnonzero(t["full"])).items():
        ci = bootstrap(d, r[ix])
        for task in ["help", "answer", "joint", "after", "kill", "stop", "trade", "clean", "lead", "quietlead"]:
            if name != "all" and task not in ["help", "joint", "answer"]:
                continue
            truth = y[task][ix]
            losses = {k: (v[task][ix] - truth) ** 2 for k, v in p.items() if task in v}
            for model, ref in [
                ("log_step", "direct_step"),
                ("log_base", "direct_base"),
                ("log_step", "log_base"),
                ("log_ray", "log_step"),
                ("log_burst", "log_step"),
                ("log_burst", "log_lag"),
                ("risk_step", "log_step"),
                ("risk_step", "factor_step"),
                ("factor_step", "direct_step"),
                ("factor_ray", "direct_ray"),
                ("chain_ray", "single_ray"),
                ("chain_ray", "factor_ray"),
                ("single_ray", "direct_ray"),
                ("factor_step", "direct_base"),
                ("factor_ray", "direct_step"),
                ("factor_ray", "factor_step"),
                ("factor_ray", "factor_peer"),
                ("factor_ray", "factor_rotate"),
                ("factor_ray", "factor_stale"),
                ("factor_step", "factor_shot"),
                ("factor_step", "factor_team"),
                ("factor_step", "factor_swap"),
                ("factor_step", "factor_prior"),
                ("factor_now", "factor_wrong"),
                ("factor_now", "factor_old"),
                ("direct_ray", "direct_step"),
                ("direct_ray", "direct_peer"),
                ("direct_ray", "direct_rotate"),
                ("direct_ray", "direct_stale"),
            ]:
                if model not in losses or ref not in losses:
                    continue
                if task not in ["help", "answer"] and ref not in [
                    "direct_step",
                    "direct_ray",
                    "factor_step",
                    "log_step",
                    "log_base",
                    "log_lag",
                ]:
                    continue
                if name != "all" and ref not in ["direct_step", "direct_ray", "factor_step"]:
                    continue
                out.append(
                    dict(
                        scope=name,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(ix),
                        events=truth.sum(),
                        rate=truth.mean(),
                        predicted=p[model][task][ix].mean(),
                        brier=losses[model].mean(),
                        base=losses[ref].mean(),
                        **ci(losses[ref] - losses[model]),
                    )
                )
    return out


def run():
    d = development()[0]
    t, init, _, x, specs = build(d)
    t["win"] = init["win"]
    z = read()
    y = truth(t, z)
    print("counts", {k: int(v.sum()) for k, v in y.items()}, flush=True)
    p = predict(d, t, x, specs, y, z)
    out = assess(d, t, y, p)
    alerts(d, t, p, y, out)
    triage(d, t, p, y, out)
    pd.DataFrame(out).to_csv(OUT / "willowfinview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
