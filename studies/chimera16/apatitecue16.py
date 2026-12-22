"""Apatite. Can quiet positions foretell a first gun kill that goes untraded?

Spectator development clocks from Petalite. At least two alive each side,
an enemy pair within 1200 units, preplant and no opposing damage or gun
fire in ticks -63..0. Require no opposing positive HP loss or gunshot
in +1..63 and a unique first gun injury followed by (or simultaneous
with) a unique first opposing gun kill, both through +320. These are
labels. Earlier action, ties, no kill, unrelated early ends or missing
injuries are misses. No retrospective selection or trigger identity.

Primary fixed before scoring. Name the first killer if no opponent shoots
them dead over the following 128 ticks or through round end. All clocks
score the ten slots plus none. Compare personal weapon and discharge
history (Repeat) to current and projected lane pressure (Lanes). Both
use an identical occurrence probability. Trade is observed gun death,
not every form of death or failure. No intent or causal interpretation.

Candidate logits over all original survivors share coefficients. The
primary uses the same logits for clean and traded outcomes, estimated
on any qualifying kill, with an aggregate trade probability. Conditional
assessments of actual kills are diagnostics. Current, Motion and Lanes
use Scheelite. Motion adds a projection from preceding 16-tick motion
over a second with static smoke and wall proxies, Lanes adds shared
opponent pressure. Guns adds current weapon family, ammo and recent
held-item changes. Repeat adds personal discharge history 64..319
ticks earlier. Stale uses lags 320..575. Peer_gun and Peer_fire cycle
the added blocks among living teammates. Reverse flips the projections.
Match adds candidate weapon by victim armor, HP and range interactions.
Shuffle rotates available enemies for the equipment context.

Secondary forecasts use direct kill probabilities or a two-stage
probability of quiet through +63 times that of injury and kill given
such a quiet period. Steps factors the latter into injury then kill.
Only training strata depend on later activity. All test clocks receive
all branch estimates. Never pass held outcomes from one fit into another.

Step fits the first shooter dealing gun damage among qualifying
injuries. For each possible shooter it estimates the chance of a kill
and a ten-player conditional killer distribution. Integrate those
branches at the pause. Flat ignores variation in the conversion rate.
Rotated also assigns the first-hitter probabilities to different living
teammates. Native uses Step's own integrated event probability.
Conditional trade and team-win fits similarly marginalise over potential
killers. Won means a qualifying kill AND the killer's team winning,
not a general round-win forecast. Direct in the retrospective counts
means exactly the same ordered shooter and victim on both first injury
and first kill. Instant also requires equal ticks.

All score gains are reference minus model Brier, summed over classes
including the explicit no-event class. Strict excludes shared teams,
map and event, Teams permits map overlap, Maps excludes map only.
Intervals are paired 10,000-draw series bootstraps of fixed forecasts.
Refit panels overlap, no independent confirmation. Alerts score at
most once per round per model and threshold. Lead_time measures until
the kill, Later_action until the first action, both on correct calls.
Examples illustrate different outcomes and are selected retrospectively.
"""

import numpy as np
import pandas as pd
from edgepick16 import fit
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from petalitecue16 import first, plans, sample
from scheelitecue16 import features, shift
from scipy.special import expit, softmax
from tidetail16 import intervals


def outcomes(z):
    n = len(z["r"])
    q = np.arange(n)
    ev = np.load(OUT / "popfire-local.npz")["events"]
    events = ev[(ev[:, 2] >= 0) & (ev[:, 3] >= 0) & (ev[:, 2] // 5 != ev[:, 3] // 5) & (ev[:, 4] == 1) & (ev[:, 5] < 2)]
    r = z["r"]
    lo, hi = np.searchsorted(events[:, 0], [r, r + 1])
    count = hi - lo
    row = np.repeat(q, count)
    idx = np.arange(len(row)) + (lo + count - count.cumsum())[row]
    delta = events[idx, 1] - z["tick"][row]
    select = (delta > 0) & (delta <= 448)
    dt = delta[select]
    row = row[select]
    i, j, _, kind, hp = events[idx[select], 2:].T
    hurt = (kind == 0) & (hp > 0) & (dt <= 320)
    injury = np.full((n, 50), 999)
    np.minimum.at(injury, (row[hurt], (i * 5 + j % 5)[hurt]), dt[hurt])
    np.testing.assert_array_equal(np.minimum(injury, 193), z["damage"])
    hit = injury.min(1)
    edge = injury.argmin(1)
    u = edge // 5
    v = edge % 5 + 5 * (u < 5)
    lead = z["lead"] >= 64
    wound = lead & (hit <= 320) & ((hit[:, None] == injury).sum(1) == 1)
    deaths = z["kill"].reshape(n, 100)
    when = deaths.min(1)
    killer = deaths.argmin(1) // 10
    victim = deaths.argmin(1) % 10
    valid = (when <= 320) & ((deaths == when[:, None]).sum(1) == 1)
    kill = wound & valid
    assert (hit[kill] <= when[kill]).all() and (when[kill] >= 64).all()
    assert z["live"][q[kill], killer[kill]].all() and z["live"][q[wound], u[wound]].all()
    # Include retaliation beyond +320. Never use a warded-off death or
    # end-of-round time to decide which observations to keep.
    trade = (kind == 1) & kill[row] & (j == killer[row]) & (dt > when[row]) & (dt <= when[row] + 128)
    respond = np.full(n, -1)
    respond[row[trade]] = i[trade]
    delay = np.full(n, 999)
    delay[row[trade]] = dt[trade]
    traded = kill & (respond >= 0)
    clean = kill & ~traded
    same = kill & (u == killer)
    direct = same & (v == victim)
    team = kill & (u // 5 == killer // 5)
    win = z["frame"].win.to_numpy(bool)
    good = kill & (win == (killer < 5))
    z.update(
        hit=hit,
        u=u,
        v=v,
        killer=killer,
        victim=victim,
        when=when,
        respond=respond,
        delay=delay,
        winner=win,
        valid=valid,
        same=same,
    )
    return dict(
        lead=lead,
        wound=wound,
        kill=kill,
        traded=traded,
        clean=clean,
        same=same,
        direct=direct,
        instant=direct & (hit == when),
        answered=direct & traded,
        other=team & ~same,
        counter=kill & ~team,
        won=good,
        secured=good & clean,
        t=kill & (killer < 5),
        ct=kill & (killer >= 5),
    )


def design(z, f):
    bank, context, _ = features(z, f)
    kept = ["current", "motion", "lanes", "reverse", "guns", "peer_gun", "repeat", "stale", "peer_fire"]
    forms = {name: bank[name] for name in kept}
    n = len(context)
    s = f["state"].reshape(n, 10, 5, -1)
    i = np.arange(10)[:, None]
    j = np.arange(5)[None, :] + 5 * (i < 5)
    link = np.minimum(i, j) * 5 + np.maximum(i, j) - 5
    g = f["x"][:, link]
    with np.load(OUT / "costhurt-local.npz") as law:
        ix = np.searchsorted(law["r"], z["absolute"])
        np.testing.assert_array_equal(law["r"][ix], z["absolute"])
        armor = law["armor"][ix]
        helmet = law["helmet"][ix]
    near, aim, enemy, hp = s[..., 0], s[..., 2], s[..., 3], s[..., 19]
    z["gap"] = near
    z["approach"] = g[..., 2]
    access = near * (0.25 + 0.75 * aim) + 0.65 * s[..., 9] + 0.6 * g[..., 2] * aim + 0.3 * g[..., 4]
    pressure = near * (0.25 + 0.75 * enemy) + 0.65 * s[..., 10] + 0.6 * g[..., 2] * enemy + 0.3 * g[..., 4]

    def peak(a):
        return a.max(2)

    def exposure(wrong):
        if wrong:
            alt = np.where((i < 5)[None], shift(z["live"][:, 5:])[:, None], shift(z["live"][:, :5])[:, None])
        else:
            alt = np.arange(5)[None, None, :]
        col = alt + 5 * (i < 5)[None]
        row = np.arange(n)[:, None, None]
        hp_alt = z["snap"][row, col, 5] / 100
        arm = armor[row, col] > 0
        helm = helmet[row, col]
        fam = z["family"]
        sniper = fam == 1
        rifle = (fam == 3) | (fam == 4)
        light = fam >= 6
        rival = fam[row, col]
        return np.stack(
            [
                helmet,
                armor / 100,
                peak(access * (1 - hp_alt)),
                peak(access * (hp_alt <= 0.35)),
                peak(access * ~arm),
                peak(access * ~helm),
                peak(access * ~helm) * rifle,
                peak(access * ~arm) * light,
                peak(access * hp_alt) * sniper,
                peak(access * (1 - near)) * sniper,
                peak(access * near) * light,
                peak(access * near) * rifle,
                peak(pressure * (rival == 1)),
                peak(pressure * (rival >= 6)),
                peak(pressure * (rival == 3)),
                peak(pressure * (rival == 4)),
                peak(access * ~np.isin(rival, [0, 1, 2, 3, 4, 5])),
                peak(access * ~arm * aim),
            ],
            2,
        ).astype("f")

    forms["match"] = np.concatenate([forms["repeat"], exposure(False)], 2)
    forms["shuffle"] = np.concatenate([forms["repeat"], exposure(True)], 2)
    # Compact pressure on the actor and remaining ready opponents.
    second = np.partition(pressure, -2, axis=2)[:, :, -2]
    layer = np.stack(
        [
            peak(pressure),
            second,
            pressure.sum(2),
            peak(access),
            access.sum(2),
            peak(access) * second,
            peak(pressure * enemy),
            peak(pressure * (hp > 0.5)),
        ],
        axis=2,
    )
    z["depth"] = layer
    active = z["live"]
    counts = active.reshape(n, 2, 5).sum(2)
    resources = []
    for v in [z["snap"][:, :, 5] / 100, z["snap"][:, :, 7] / 5000, z["ready"], z["family"] == 1, z["recent"]]:
        resources.append((active * v).reshape(n, 2, 5).sum(2))
    state = np.column_stack([counts, *resources])
    full = np.c_[context, state, np.max(layer, axis=1)]
    z["vpair"] = np.stack([near, aim, enemy, g[..., 2], g[..., 4], s[..., 9], s[..., 10], s[..., 16]], 3)
    return forms, full, state


def rates(cv, y, x):
    n = len(x)
    result = {}
    agenda = [
        ("lead", np.ones(n, bool)),
        ("direct", np.ones(n, bool)),
        ("delayed", y["lead"]),
        ("wound", y["lead"]),
        ("after", y["wound"]),
        ("trade", y["kill"]),
    ]
    for split, plans_ in cv.items():
        value = {name: np.zeros(n) for name, _ in agenda}
        for train, test in plans_:
            for name, scope in agenda:
                target = y["traded"] if name == "trade" else y[name] if name in ("lead", "wound") else y["kill"]
                a = train & scope
                sample = x[a]
                mean, sd = sample.mean(0), sample.std(0).clip(min=0.04)
                xt = np.c_[np.ones(len(sample)), np.clip((sample - mean) / sd, -5, 5)]
                v = logistic(xt, target[a], penalty=150.0)
                value[name][test] = expit(v[0] + np.clip((x[test] - mean) / sd, -5, 5) @ v[1:])
        value["clock"] = value["lead"] * value["delayed"]
        value["injury"] = value["lead"] * value["wound"]
        value["steps"] = value["injury"] * value["after"]
        result[split] = value
    return result


def assignment(z, y, forms, cv):
    p = {s: {} for s in cv}
    for key in [*forms, "hurt"]:
        x = forms[key] if key != "hurt" else forms["repeat"]
        valid = y["wound" if key == "hurt" else "kill"]
        truth = np.arange(10) == z["u" if key == "hurt" else "killer"][:, None]
        for split, fold in cv.items():
            if split != "strict" and key not in ("lanes", "guns", "repeat", "match", "hurt"):
                continue
            ans = np.zeros_like(truth, float)
            for a, b in fold:
                mask = a & valid
                beta = fit(x[mask], z["live"][mask], truth[mask])
                ans[b] = softmax(np.where(z["live"][b], x[b] @ beta, -np.inf), axis=1)
            np.testing.assert_allclose(ans.sum(1), 1)
            p[split][key] = ans
        print("model", key, flush=True)
    return p


def relative(z, idx, shot):
    # Conditional first killer choice. Everyone alive at the original read
    # remains eligible. No observed victim or future pose is used.
    j = np.arange(10)[None, :]
    who = shot[:, None]
    ally = (who // 5 == j // 5) & (who != j)
    opponent = who // 5 != j // 5
    x = z["snap"][idx]
    offset = x[:, :, :3] - x[np.arange(len(x)), shot, None, :3]
    dist = np.linalg.norm(offset, axis=2)
    near = np.exp(-dist / 500)
    same = who == j
    relation = z["vpair"][idx[:, None], j, who % 5]
    eligible = relation * opponent[:, :, None]
    other = np.stack(
        [
            same,
            ally,
            near * ally,
            near * opponent,
            same * z["recent"][idx],
            same * z["ready"][idx],
            same * z["snap"][idx, :, 5] / 100,
        ],
        axis=2,
    )
    return np.concatenate([other, eligible], axis=2).astype("f")


def branches(z, y, forms, state, cv, rates_, p):
    # Training-only first wound and kill roles. Evaluate every hypothetical
    # role at held cutoffs. The first kill cannot require a shot to still
    # be in progress at the original pause.
    n = len(z["r"])
    actors = np.arange(10)
    x = forms["repeat"]
    direct = state[:, ::2] - state[:, 1::2]
    sign = 1 - 2 * (actors >= 5)
    margin = sign[None, :, None] * direct[:, None, :]
    feat = np.concatenate([x, z["depth"], margin], 2)
    normal = shift(z["live"][:, :5])
    changed = np.column_stack([normal, shift(z["live"][:, 5:]) + 5])
    for split, folds in cv.items():
        hurt = p[split]["hurt"]
        q = rates_[split]
        resp = {k: np.zeros((n, 10)) for k in ("convert", "trade", "advantage", "flat", "wrong")}
        full = np.zeros((n, 10))
        for a, b in folds:
            incident = a & y["kill"]
            who = z["u"][incident]
            aug = relative(z, np.flatnonzero(incident), who)
            xt = np.concatenate([x[incident], aug], axis=2)
            target = z["killer"][incident, None] == actors
            beta = fit(xt, z["live"][incident], target)
            rows = np.flatnonzero(b)
            at = np.repeat(rows, 10)
            link = relative(z, at, np.tile(actors, len(rows))).reshape(len(rows), 10, 10, -1)
            logits = (x[b] @ beta[: x.shape[-1]])[:, None, :] + link @ beta[x.shape[-1] :]
            cond = softmax(np.where(z["live"][b, None, :], logits, -np.inf), axis=2)
            # Forecast occurrence given a potential first shooter. Estimate
            # trade and winner probabilities conditional on potential killer.
            for key, name, use, role in [
                ("convert", "kill", a & y["wound"], "u"),
                ("trade", "traded", incident, "killer"),
                ("advantage", "won", incident, "killer"),
            ]:
                t = feat[use, z[role][use]]
                mean, sd = t.mean(0), t.std(0).clip(min=0.06)
                design = np.c_[np.ones(len(t)), np.clip((t - mean) / sd, -5, 5)]
                beta = logistic(design, y[name][use], penalty=160)
                prob = expit(beta[0] + np.clip((feat[b] - mean) / sd, -5, 5) @ beta[1:])
                resp[key][b] = prob
            potential = hurt[b] * resp["convert"][b]
            full[b] = np.einsum("bi,bij->bj", potential, cond)
            resp["flat"][b] = np.einsum("bi,bij->bj", hurt[b], cond)
            placebo = np.take_along_axis(hurt[b], changed[b], axis=1) * z["live"][b]
            np.testing.assert_allclose(placebo.sum(1), 1)
            resp["wrong"][b] = np.einsum("bi,bij->bj", placebo, cond)
        p[split]["step"] = full / full.sum(1, keepdims=True)
        p[split]["flat"] = resp["flat"]
        p[split]["rotated"] = resp["wrong"]
        q["native"] = q["injury"] * full.sum(1)
        q["conditional_trade"] = resp["trade"]
        q["conditional_won"] = resp["advantage"]
        np.testing.assert_allclose(p[split]["step"].sum(1), 1)


def score(z, y, q, p):
    rows = []
    n = len(z["r"])
    ix = np.arange(n)
    live = ix >= 0

    def grade(split, scope, task, obs, forecasts, tests, mask=live):
        ref = obs[mask]
        info = {}
        for name, prob in forecasts.items():
            v = prob[mask]
            assert np.isfinite(v).all() and (v >= -1e-8).all()
            error = v - ref
            if v.ndim == 2:
                assert v.sum(1).max() < 1.000001
                loss = (error**2).sum(1) + error.sum(1) ** 2
                top = ref[np.arange(len(v)), v.argmax(1)].sum()
            else:
                loss = error**2
                top = np.nan
            info[name] = loss, v.sum() / len(v), top
        change = np.column_stack([info[a][0] - info[b][0] for a, b in tests])
        ci = intervals(z["frame"].iloc[mask], np.ones(len(ref)) / len(ref), change)
        for j, (base, key) in enumerate(tests):
            cost, expected, right = info[key]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    target=task,
                    base=base,
                    model=key,
                    n=len(ref),
                    events=ref.sum(),
                    rate=ref.sum() / len(ref),
                    prob=expected,
                    correct=right,
                    previous=info[base][2],
                    reference=info[base][0].mean(),
                    brier=cost.mean(),
                    gain=change[:, j].mean(),
                    series=ci["series_n"][j],
                    up=ci["series_up"][j],
                    lo=ci["series_low"][j],
                    hi=ci["series_high"][j],
                    omit=ci["series_omit_min"][j],
                )
            )

    eye = np.arange(10) == z["killer"][:, None]

    def sides(x):
        return x.reshape(n, 2, 5).sum(2)

    for s, ranks in p.items():
        r = q[s]
        strict = s == "strict"
        compare = [
            ("lanes", "repeat"),
            ("lanes", "guns"),
            ("guns", "repeat"),
            ("repeat", "match"),
            ("repeat", "step"),
            ("flat", "step"),
            ("rotated", "flat"),
        ]
        if strict:
            compare.extend(
                [
                    ("current", "motion"),
                    ("motion", "lanes"),
                    ("reverse", "lanes"),
                    ("stale", "repeat"),
                    ("peer_fire", "repeat"),
                    ("peer_gun", "guns"),
                    ("shuffle", "match"),
                ]
            )
        timing = {key: r[key] for key in ["direct", "clock", "steps", "native"]}
        grade(s, "all", "occurrence", y["kill"], timing, [("direct", "clock"), ("clock", "steps"), ("steps", "native")])
        for label in ["clean", "traded", "kill"]:
            gate = 1 - r["trade"] if label == "clean" else r["trade"] if label == "traded" else 1.0
            mass = r["clock"] * gate
            truth = eye & y[label][:, None]
            methods = {name: mass[:, None] * v for name, v in ranks.items()}
            grade(s, "name", label, truth, methods, compare)
            grade(s, "side", label, sides(truth), {k: sides(v) for k, v in methods.items()}, compare)
            if label != "traded":
                grade(s, "if_event", label, truth, ranks, [("lanes", "repeat"), ("repeat", "step")], y[label])
        # More flexible branch forecasts. Assign each hypothetical killer
        # their own probability of getting traded or winning the round.
        tests = [("aggregate", "actor"), ("actor", "native")]
        for label in ["clean", "traded", "won"]:
            cond = r["conditional_won"] if label == "won" else r["conditional_trade"]
            if label == "clean":
                cond = 1 - cond
            named = r["clock"][:, None] * ranks["repeat"] * cond
            flow = r["native"][:, None] * ranks["step"] * cond
            if label == "won":
                models = {"actor": named, "native": flow, "lanes": r["clock"][:, None] * ranks["lanes"] * cond}
                pairs = [("lanes", "actor"), ("actor", "native")]
            else:
                bg = 1 - r["trade"] if label == "clean" else r["trade"]
                models = {"actor": named, "native": flow, "aggregate": (r["clock"] * bg)[:, None] * ranks["repeat"]}
                pairs = tests
            event = eye & y[label][:, None]
            grade(s, "branch_name", label, event, models, pairs)
            grade(s, "branch_side", label, sides(event), {k: sides(v) for k, v in models.items()}, pairs)
            grade(s, "branch_event", label, y[label], {k: v.sum(1) for k, v in models.items()}, pairs)
        outcome = eye & y["kill"][:, None]
        schemes = dict(
            raw=r["direct"][:, None] * ranks["lanes"],
            later=r["clock"][:, None] * ranks["lanes"],
            repeat=r["clock"][:, None] * ranks["repeat"],
            native=r["native"][:, None] * ranks["step"],
        )
        tests = [("raw", "later"), ("raw", "repeat"), ("repeat", "native")]
        grade(s, "clock_name", "kill", outcome, schemes, tests)
        grade(s, "clock_side", "kill", sides(outcome), {k: sides(v) for k, v in schemes.items()}, tests)
    return rows


def stats(y, mask):
    return {k: int((v & mask).sum()) for k, v in y.items()}


def example(z, k, name, chosen, p, base):
    frame = z["frame"].iloc[k]
    i, j = z["killer"][k], z["victim"][k]
    print(
        name,
        frame["demo"],
        "round",
        frame["round"],
        "seconds",
        frame["seconds"],
        "row",
        z["absolute"][k],
        "tick",
        z["tick"][k],
        "call",
        slot(chosen),
        "p",
        round(float(p), 3),
        "base",
        round(float(base), 3),
        "weapon",
        z["family"][k, chosen],
        "recent",
        int(z["recent"][k, chosen]),
        "first_action",
        z["lead"][k],
        "wound",
        slot(z["u"][k]),
        slot(z["v"][k]),
        z["hit"][k],
        "kill",
        slot(i),
        slot(j),
        z["when"][k],
        "wall_now",
        int(z["screen"][k, chosen]),
        "projection",
        round(float(z["open"][k, chosen]), 2),
        "trade",
        slot(z["respond"][k]),
        z["delay"][k],
        "winner",
        "T" if z["winner"][k] else "CT",
    )


def alerts(z, y, q, p):
    n = len(z["r"])
    raw = q["direct"][:, None] * p["lanes"]
    later = q["clock"][:, None] * p["lanes"]
    repeat = q["clock"][:, None] * p["repeat"]
    step = q["native"][:, None] * p["step"]
    untraded = step * (1 - q["conditional_trade"])
    side = step.reshape(n, 2, 5).sum(2)
    rows = [dict(split="strict", scope="sample", target="all", n=n, **stats(y, z["r"] >= 0))]
    for label, name, prob in [
        ("kill", "raw", raw),
        ("kill", "later", later),
        ("kill", "repeat", repeat),
        ("kill", "native", step),
        ("clean", "native", untraded),
        ("side", "native", side),
    ]:
        actor = prob.argmax(1)
        if label == "side":
            truth = y["kill"]
            choice = z["killer"] // 5
            thresholds = (0.3, 0.4, 0.5)
        else:
            choice = z["killer"]
            truth = y[label]
            thresholds = (0.15, 0.20, 0.25, 0.30)
        chance = prob.max(1)
        for cut in thresholds:
            ix = first(z, chance, cut)
            if not len(ix):
                continue
            correct = truth & (choice == actor)
            hit = np.zeros(n, bool)
            hit[ix] = correct[ix]
            lead = z["when"][hit] / 64
            warnings = z["lead"][hit] / 64
            rows.append(
                dict(
                    split="strict",
                    scope="call",
                    target=label,
                    model=name,
                    threshold=cut,
                    n=len(ix),
                    events=hit.sum(),
                    rate=hit.sum() / len(ix),
                    prob=chance[ix].mean(),
                    later_action=np.median(warnings) if hit.any() else np.nan,
                    lead_time=np.median(lead) if hit.any() else np.nan,
                    two_seconds=(lead >= 2).sum(),
                    miss=len(ix) - hit.sum(),
                    wrong=int(truth[ix].sum() - hit.sum()),
                    too_soon=int((~y["lead"][ix]).sum()),
                    **stats(y, hit),
                )
            )
            if name == "native" and label == "kill" and cut == 0.20:
                for tag, subset in [
                    ("hit", hit & y["clean"]),
                    ("traded", hit & y["traded"]),
                    ("answer", hit & y["counter"]),
                    ("wrong", ~hit & y["kill"]),
                ]:
                    use = ix[subset[ix]]
                    if len(use):
                        pick = np.argsort(chance[use] + 0.25 * z["recent"][use, actor[use]])
                        k = use[pick[-1]]
                        example(z, k, tag, actor[k], chance[k], raw[k, actor[k]])
    for key, flag in [
        ("same", y["direct"]),
        ("instant", y["instant"]),
        ("swap", y["counter"]),
        ("fresh", z["recent"][np.arange(n), z["killer"]] > 0),
        ("quiet", z["recent"][np.arange(n), z["killer"]] == 0),
    ]:
        mask = flag & y["kill"]
        rows.append(dict(split="strict", scope="observed", target=key, n=mask.sum(), **stats(y, mask)))
    return rows


def main():
    z, f = sample()
    y = outcomes(z)
    forms, x, state = design(z, f)
    cv = plans(z)
    q = rates(cv, y, x)
    p = assignment(z, y, forms, cv)
    branches(z, y, forms, state, cv, q, p)
    rows = score(z, y, q, p)
    rows += alerts(z, y, q["strict"], p["strict"])
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "apatitecue.csv", index=False, float_format="%.10g")
    keep = (report.split == "strict") & (
        ((report.scope == "name") & (report.target == "clean"))
        | report.scope.isin(["clock_name", "clock_side", "branch_name"])
    )
    print(
        report.loc[
            keep, ["scope", "target", "base", "model", "events", "correct", "reference", "brier", "gain", "lo", "hi"]
        ]
        .round(7)
        .to_string(index=False)
    )
    print(
        report.loc[
            (report.scope == "call") & (report.model == "native"),
            ["target", "threshold", "n", "events", "rate", "prob", "lead_time", "too_soon", "won"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
