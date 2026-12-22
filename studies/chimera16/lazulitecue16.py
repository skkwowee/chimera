"""Lazulite. Is closing along an accessible route useful two seconds before a fight?

Development preplant pauses from Petalite. At least two alive each side,
one enemy pair within 1200 units and no opposing HP loss or gun discharge
in ticks -63..0. Predict a unique first opposing gun kill at +128..320,
requiring no opposing positive HP or firearm discharge within ticks +1..127.
Earlier action, tied first kills, no kill and short rounds are negatives.

Primary set before scoring. Which side takes and retains the first gun
lead? Require positive net opposing firearm kills through the following
192 ticks after the kill or the end of the round. The third state includes
all other cases. This is net change rather than absolute roster balance.
Score all clocks by summed Brier with strict held series, blocking event,
both teams and map. Compare Corridor against the same two-stage Apatite
clock and role baselines. Corridor adds shortest navigation path, change
in separation and near support to distinguish converging fights from
close but inaccessible opponents. No claim of causation or perception.

Raw uses the current Apatite aggregate controls (clock, resources, aim,
readiness and projection from the last 16 ticks), a forecast that action
waits two seconds, then conditional kill incidence. It assigns a killer
among the initial survivors using Scheelite Lanes, then forecasts outcomes
given each hypothetical killer, integrating over all possibilities.
Raw uses the same roster, pressure and resource margins in the follow-up
model. Actual labels identify roles and risk sets only in training and
in the explicitly conditional Given and Observed diagnostics.

Corridor uses directed navigation distances from Pairpaths at the cutoff
and one second earlier. Missing paths inherit undirected then straight
distance. Projected proximity is an exponential of remaining separation,
extrapolating a clipped blend of one-second route closure and 0.25s change
in direct range over one and 2.5 seconds. Include allied proximity and
opportunities against the same opponents. These are approximations, not
actual future decisions, line traces or collisions. Straight substitutes
Euclidean distances, Still freezes the current route, Reverse negates
closure before projection and Wrong moves closure to another live ally.
The all-clock timing fits apply one joint Newton update to augment the
reference logistic fit with each route block. Role and follow-up models
are fully refit. Quiet, Late, Time, Assignment and Payoff change only
one component. Staged integrates the chance of a reply within 3 seconds
with the chance of still leading after an opposing kill.

Direct learns the endpoint in one step. Two separates quiet at seconds
one and two. Onset also tests estimating the next action in the third
second versus later, with Hazards combining both changes. After Reverse
scored well in the pilot, Memory uses old and mean observed distances,
Unsigned treats all speed magnitudes as closing, and Bidirectional takes
the equal mixture of Forward and Reverse probabilities. All secondary
contrasts are exploratory. No independent validation. Teams allows shared
maps, Maps excludes map only. Panels overlap. Paired 95 percent intervals
come from 10,000 whole-series resamples, keeping trained predictions fixed.
Gains are reference minus model Brier, summed over classes including none.

Clean requires no opposing gun death of the first killer through the next
two seconds. Trade is its complement on first kills. Banked requires the
team retaining net advantage and winning. Alerts take the earliest call
per round per rule. Action predicts a qualifying kill, Held_side names
the team retaining a lead, and Name identifies the first killer. Early
counts misses from action in ticks 1..127. Onset and Time measure median
seconds until the first action and first kill on correct calls only.
Examples are selected to illustrate different outcomes retrospectively.
"""

import numpy as np
import pandas as pd
from apatitecue16 import design
from edgepick16 import fit
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from petalitecue16 import first, plans, sample
from scheelitecue16 import shift
from scipy.special import expit, softmax
from sugilitecue16 import forecast
from tidetail16 import intervals


def labels(z):
    deaths = z["kill"].reshape(-1, 100)
    n = len(deaths)
    firsttick = deaths.min(1)
    idx = deaths.argmin(1)
    victim = idx % 10
    killer = idx // 10
    lead = z["lead"]
    wait = lead >= 128
    event = wait & (firsttick <= 320) & ((firsttick[:, None] == deaths).sum(1) == 1)
    assert (firsttick[event] >= 128).all()
    assert z["live"][np.arange(n), killer][event].all()
    log = np.load(OUT / "popfire-local.npz")["events"]
    death = log[
        (log[:, 2] >= 0) & (log[:, 3] >= 0) & (log[:, 5] == 1) & (log[:, 4] == 1) & (log[:, 2] // 5 != log[:, 3] // 5)
    ]
    r = z["r"]
    lo, hi = np.searchsorted(death[:, 0], [r, r + 1])
    count = hi - lo
    row = np.repeat(np.arange(n), count)
    k = np.arange(len(row)) + (lo + count - count.cumsum())[row]
    actor, target = death[k, 2:4].T
    lag = death[k, 1] - z["tick"][row]
    follow = lag - firsttick[row]
    active = event[row] & (follow >= 0) & (follow <= 192)
    ours = actor // 5 == killer[row] // 5
    plus = np.bincount(row[active & ours], minlength=n)
    minus = np.bincount(row[active & ~ours], minlength=n)
    assert ((plus > 0) == event).all()
    answered = active & ~ours & (target == killer[row]) & (follow > 0) & (follow <= 128)
    trade = np.full(n, 999)
    who = np.full(n, -1)
    trade[row[answered]] = lag[answered]
    who[row[answered]] = actor[answered]
    other = active & ~ours
    next_opponent = np.full(n, 999)
    np.minimum.at(next_opponent, row[other], lag[other])
    ahead = event & (plus > minus)
    win = event & (z["frame"].win.to_numpy(bool) == (killer < 5))
    traded = event & (trade <= 512)
    z.update(
        killer=killer, victim=victim, when=firsttick, plus=plus, minus=minus, reply=next_opponent, trade=trade, who=who
    )
    return dict(
        wait=wait,
        kill=event,
        trade=traded,
        held=ahead,
        swing=event & (plus < minus),
        tied=event & (plus == minus),
        unanswered=event & (minus == 0),
        clean=event & ~traded,
        multiple=event & (plus >= 2),
        won=win,
        banked=ahead & win,
    )


def routes(z, f):
    x = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[z["absolute"]]
    h = z["snap"]
    n = len(h)
    live = z["live"]
    i = np.arange(10)[:, None]
    j = (i < 5) * 5 + np.arange(5)[None, :]
    ally = (i >= 5) * 5 + np.arange(5)[None, :]
    combat = live[:, :, None] & live[:, j]
    support = live[:, :, None] & live[:, ally] & (ally != i)
    np.testing.assert_allclose(
        x[:, 1, :, :, 0], np.linalg.norm(h[:, :, None, :3] - h[:, None, :, :3], axis=3), atol=1e-3
    )
    s = f["state"].reshape(n, 10, 5, -1)
    aim = s[..., 2]
    oppose = s[..., 3]
    ready = s[..., 16]
    forward = f["x"][:, np.minimum(i, j) * 5 + np.maximum(i, j) - 5, 2]
    # Quarter-second fast change supplements one-second persistent closure.
    pos = z["pos"][:, -3, :, :3]
    then = np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
    delta = (then - x[:, 1, i, j, 0]) * 4
    view = s[..., 13]
    z["route"] = x[:, 1, :, :, 3]
    z["straight"] = x[:, 1, :, :, 0]

    # Keep route uncertainty in the sample. Fallback to undirected or
    # Euclidean distance is built into Pairpaths where roads are missing.
    def block(key):
        col = 0 if key == "straight" else 3
        now = x[:, 1, :, :, col]
        old = x[:, 0, :, :, col]
        road = now[:, i, j]
        change = np.clip(old[:, i, j] - road, -450, 450)
        velocity = np.clip(0.65 * change + 0.35 * delta, -400, 400)
        if key == "unsigned":
            velocity = np.abs(velocity)
            change = np.abs(change)
        if key == "memory":
            # Explore recent proximity after reversal also scored well.
            # Measure directly observed route change over the past second.
            velocity = change.clip(-350, 350)
        if key == "still":
            velocity = velocity * 0
            change = change * 0
        elif key == "reverse":
            velocity = -velocity
            change = -change
        elif key == "wrong":
            # Transfer the moving subject's closure from a different
            # live player on the same team, retaining the same enemies.
            peer = np.column_stack([shift(live[:, :5]), shift(live[:, 5:]) + 5])
            velocity = velocity[np.arange(n)[:, None], peer]
            change = change[np.arange(n)[:, None], peer]
        near = np.exp(-road / 650) * combat

        def projected(dt):
            if key == "memory":
                gap = old[:, i, j] if dt == 1 else 0.5 * (road + old[:, i, j])
                return np.exp(-gap / 500) * combat
            return np.exp(-np.maximum(road - dt * velocity, 0) / 500) * combat

        soon = projected(1)
        late = projected(2.5)
        rise = late - soon
        held = late * (1 - view) * (1 - forward)
        closer = near * np.clip(change / 250, 0, 1)
        team = np.exp(-now[:, i, ally] / 450) * support
        assistance = team.max(2)
        guard = (team * z["ready"][:, ally]).max(2)
        second = np.partition(late, -2, axis=2)[:, :, -2]
        pressure = late * (0.25 + 0.75 * aim)
        rivals = late * (0.25 + 0.75 * oppose)
        # Shared closing on the same enemy by another live teammate.
        same = (late[:, ally] * team[:, :, :, None]).max(2)

        def top(v):
            return v.max(2)

        player = np.stack(
            [
                top(near),
                near.sum(2),
                top(closer),
                top(soon),
                top(late),
                top(rise),
                top(held),
                top(held * aim),
                top(pressure),
                top(rivals),
                top(late * ready),
                second,
                top(late * same),
                top(pressure * same),
                assistance,
                guard,
                top(rivals) * guard,
                top(pressure) * assistance,
                top(late * (1 - aim)),
                top(late * aim * oppose),
            ],
            axis=2,
        )
        selected = player[:, :, [0, 2, 3, 4, 5, 6, 7, 8, 11, 12, 16, 19]]
        global_ = np.c_[selected.max(1), selected.sum(1)]
        return player.astype("f"), global_

    return {name: block(name) for name in ["straight", "still", "reverse", "wrong", "corridor", "unsigned", "memory"]}


def clock(z, y, x, extra, cv):
    # Estimate the survival law first, without knowing which action
    # breaks quiet. The sequential models integrate all possible timings.
    n = len(x)
    odds = {}
    covariates = {}
    for name, (_, a) in extra.items():
        # Stationary projections have identically equal horizons, zero
        # closure. Don't insert duplicate columns into a Newton update.
        covariates[name] = a if name != "still" else a[:, np.r_[0, 2, 5:12, 12, 14, 17:24]]
    for s, groups in cv.items():
        train, test = tuple(np.stack(u) for u in zip(*groups, strict=True))
        _, q = forecast(x, covariates, dict(wait=y["wait"]), (train, test))
        _, p = forecast(x, covariates, dict(kill=y["kill"]), (train & y["wait"], test))
        freq = {name: value * p["kill"][name] for name, value in q["wait"].items()}
        # Ablations re-use exact probabilities.
        freq.update(quiet=q["wait"]["corridor"] * p["kill"]["raw"], late=q["wait"]["raw"] * p["kill"]["corridor"])
        before = z["lead"] >= 64
        all_ = np.ones(n, bool)
        observables = {
            "direct": (all_, y["kill"]),
            "first": (all_, before),
            "second": (before, y["wait"]),
            "third": (y["wait"], z["lead"] >= 192),
            "break": (y["wait"] & (z["lead"] < 192), y["kill"]),
            "after": (z["lead"] >= 192, y["kill"]),
        }
        prob = {tag: np.zeros(n) for tag in observables}
        for a, b in groups:
            for key, (scope, target) in observables.items():
                mask = a & scope
                sub = x[mask]
                mean, sd = sub.mean(0), sub.std(0).clip(min=0.025)
                tr = np.c_[np.ones(len(sub)), np.clip((sub - mean) / sd, -5, 5)]
                beta = logistic(tr, target[mask], penalty=100.0)
                prob[key][b] = expit(beta[0] + np.clip((x[b] - mean) / sd, -5, 5) @ beta[1:])
        survival = prob["first"] * prob["second"]
        post = prob["third"] * prob["after"] + (1 - prob["third"]) * prob["break"]
        freq.update(
            direct=prob["direct"],
            two=survival * p["kill"]["raw"],
            onset=q["wait"]["raw"] * post,
            hazards=survival * post,
        )
        odds[s] = freq
        print("timing", s, flush=True)
    return odds


def role(z, y, forms, extra, cv):
    n = len(z["r"])
    target = np.arange(10) == z["killer"][:, None]
    pred = {s: {} for s in cv}
    for name in ["raw", *extra]:
        old = forms["lanes"]
        x = old if name == "raw" else np.concatenate([old, extra[name][0]], axis=2)
        for s, groups in cv.items():
            p = np.zeros((n, 10))
            for a, b in groups:
                tr = a & y["kill"]
                beta = fit(x[tr], z["live"][tr], target[tr])
                p[b] = softmax(np.where(z["live"][b], x[b] @ beta, -np.inf), axis=1)
            np.testing.assert_allclose(p.sum(1), 1)
            pred[s][name] = p
        print("role", name, flush=True)
    return pred


def retain(z, y, forms, state, extra, cv):
    # Train follow-up outcomes only on the observed killer of each
    # training fight. Evaluate every potential killer at test time.
    n = len(z["r"])
    side = np.arange(10) < 5
    margin = (state[:, ::2] - state[:, 1::2])[:, None, :] * np.where(side, 1, -1)[None, :, None]
    old = np.concatenate([forms["lanes"], z["depth"], margin], axis=2)
    results = {s: {} for s in cv}
    for name in ["raw", *extra]:
        x = old if name == "raw" else np.concatenate([old, extra[name][0]], 2)
        for s, groups in cv.items():
            labels = ["held"]
            if name in ("raw", "corridor"):
                labels.extend(["clean", "won", "banked", "unanswered", "retook"])
            paths = {tag: np.zeros((n, 10)) for tag in labels}
            for a, b in groups:
                for subset in ["normal", "conditional"] if "retook" in labels else ["normal"]:
                    m = a & y["kill"]
                    if subset == "conditional":
                        m &= ~y["unanswered"]
                        targets = ["retook"]
                    else:
                        targets = [tag for tag in labels if tag != "retook"]
                    train = x[m, z["killer"][m]]
                    mean, sd = train.mean(0), train.std(0).clip(min=0.06)
                    xt = np.c_[np.ones(len(train)), np.clip((train - mean) / sd, -5, 5)]
                    beta = np.stack(
                        [logistic(xt, y[tag if tag != "retook" else "held"][m], penalty=180.0) for tag in targets],
                        axis=1,
                    )
                    values = expit(beta[0] + np.clip((x[b] - mean) / sd, -5, 5) @ beta[1:])
                    for j, key in enumerate(targets):
                        paths[key][b] = values[:, :, j]
            if "retook" in paths:
                paths["staged"] = paths["unanswered"] + (1 - paths["unanswered"]) * paths["retook"]
            results[s][name] = paths
    return results


def side(prob):
    return prob.reshape(-1, 2, 5).sum(2)


def scoring(z, y, odds, ranks, retention):
    rows = []
    n = len(z["r"])
    live = np.ones(n, bool)
    name = np.arange(10) == z["killer"][:, None]

    def compare(split, level, label, truth, bank, tests, mask=live):
        target = truth[mask]
        count = len(target)
        results = {}
        for key, v in bank.items():
            pred = v[mask]
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            d = pred - target
            if pred.ndim == 2:
                assert pred.sum(1).max() <= 1.000001
                loss = (d * d).sum(1) + d.sum(1) ** 2
                correct = target[np.arange(count), pred.argmax(1)].sum()
            else:
                loss = d * d
                correct = np.nan
            results[key] = loss, correct, pred.sum() / count
        gain = np.column_stack([results[a][0] - results[b][0] for a, b in tests])
        ci = intervals(z["frame"].iloc[mask], np.ones(count) / count, gain)
        for j, (baseline, method) in enumerate(tests):
            error, correct, prob = results[method]
            rows.append(
                dict(
                    split=split,
                    scope=level,
                    target=label,
                    base=baseline,
                    model=method,
                    n=count,
                    events=target.sum(),
                    rate=target.sum() / count,
                    prob=prob,
                    correct=correct,
                    previous=results[baseline][1],
                    brier=error.mean(),
                    reference=results[baseline][0].mean(),
                    gain=gain[:, j].mean(),
                    series=ci["series_n"][j],
                    up=ci["series_up"][j],
                    low=ci["series_low"][j],
                    high=ci["series_high"][j],
                    leave=ci["series_omit_min"][j],
                )
            )

    def grade(s, kind, label, m, tests):
        outcome = y[label][:, None] & name
        compare(s, kind + "_side", label, side(outcome), {k: side(a) for k, a in m.items()}, tests)
        compare(s, kind + "_name", label, outcome, m, tests)
        compare(s, kind + "_any", label, y[label], {k: a.sum(1) for k, a in m.items()}, tests)

    comparisons = [(name, "corridor") for name in ["raw", "straight", "still", "reverse", "wrong"]]
    for s, rank in ranks.items():
        q = odds[s]
        branch = retention[s]
        timing = [
            ("direct", "raw"),
            ("raw", "two"),
            ("raw", "onset"),
            ("raw", "hazards"),
            ("raw", "quiet"),
            ("raw", "late"),
            ("quiet", "corridor"),
            ("late", "corridor"),
        ]
        diagnostics = [
            ("still", "memory"),
            ("corridor", "memory"),
            ("corridor", "unsigned"),
            ("corridor", "bidirectional"),
            ("reverse", "bidirectional"),
        ]
        q["bidirectional"] = 0.5 * (q["corridor"] + q["reverse"])
        compare(s, "timing", "kill", y["kill"], q, timing + comparisons + diagnostics)
        base = q["raw"][:, None] * rank["raw"]
        for label in ("kill", "held", "clean", "won", "banked"):
            full = {}
            for key in rank:
                if label != "kill" and label not in branch[key]:
                    continue
                fee = 1.0 if label == "kill" else branch[key][label]
                full[key] = q[key][:, None] * rank[key] * fee
            if label in ("kill", "held"):
                full["bidirectional"] = 0.5 * (full["corridor"] + full["reverse"])
                tests = comparisons + diagnostics
            else:
                tests = [("raw", "corridor")]
            if label == "held":
                # Keep two factors fixed in each single-component audit.
                full.update(
                    assignment=q["raw"][:, None] * rank["corridor"] * branch["raw"]["held"],
                    time=q["corridor"][:, None] * rank["raw"] * branch["raw"]["held"],
                    payoff=base * branch["corridor"]["held"],
                    staged=q["corridor"][:, None] * rank["corridor"] * branch["corridor"]["staged"],
                    direct=q["direct"][:, None] * rank["raw"] * branch["raw"]["held"],
                )
                tests = tests + [
                    ("direct", "raw"),
                    ("raw", "time"),
                    ("raw", "assignment"),
                    ("raw", "payoff"),
                    ("corridor", "staged"),
                ]
            grade(s, "all", label, full, tests)
        compare(s, "given", "kill", name, rank, comparisons, y["kill"])
        for label in ("held", "clean", "won", "banked"):
            by_actor = {key: v[label][np.arange(n), z["killer"]] for key, v in branch.items() if label in v}
            tests = comparisons if label == "held" else [("raw", "corridor")]
            if label == "held":
                by_actor["staged"] = branch["corridor"]["staged"][np.arange(n), z["killer"]]
                tests = tests + [("corridor", "staged")]
            compare(s, "given_actor", label, y[label], by_actor, tests, y["kill"])
    return rows


def count(y, mask):
    return {k: int((v & mask).sum()) for k, v in y.items()}


def example(z, k, method, tag, actor, prob, base):
    fr = z["frame"].iloc[k]
    i, j = z["killer"][k], z["victim"][k]
    print(
        method,
        tag,
        fr["demo"],
        "round",
        fr["round"],
        "seconds",
        fr["seconds"],
        "row",
        z["absolute"][k],
        "tick",
        z["tick"][k],
        "forecast",
        actor,
        "p",
        round(float(prob), 3),
        "ref",
        round(float(base), 3),
        "first",
        z["lead"][k],
        "kill",
        slot(i),
        slot(j),
        z["when"][k],
        "distance",
        np.round(z["straight"][k, i, j]),
        "route",
        np.round(z["route"][k, i, j]),
        "respond",
        slot(z["who"][k]),
        z["trade"][k],
        "other",
        z["reply"][k],
        "final",
        z["plus"][k],
        z["minus"][k],
        "T won",
        fr["win"],
    )


def alerts(z, y, odds, ranks, retention):
    n = len(z["r"])
    rows = [dict(split="strict", scope="sample", target="all", n=n, **count(y, z["r"] >= 0))]
    predicted = {k: odds[k][:, None] * ranks[k] for k in ranks}
    kept = {k: v * retention[k]["held"] for k, v in predicted.items()}
    predicted["bidirectional"] = 0.5 * (predicted["corridor"] + predicted["reverse"])
    kept["bidirectional"] = 0.5 * (kept["corridor"] + kept["reverse"])
    for model in ["raw", "corridor", "reverse", "bidirectional"]:
        for kind, thresholds in [
            ("action", [0.20, 0.30, 0.40]),
            ("held_side", [0.12, 0.16, 0.20]),
            ("name", [0.10, 0.15, 0.20]),
        ]:
            if kind == "held_side":
                q = side(kept[model])
                ref = side(kept["raw"])
                chosen = q.argmax(1)
                correct = y["held"] & (z["killer"] // 5 == chosen)
            elif kind == "name":
                q = predicted[model]
                ref = predicted["raw"]
                chosen = q.argmax(1)
                correct = y["kill"] & (z["killer"] == chosen)
            else:
                q = odds[model][:, None]
                ref = odds["raw"][:, None]
                chosen = q.argmax(1)
                correct = y["kill"]
            top = q.max(1)
            for cut in thresholds:
                ix = first(z, top, cut)
                if not len(ix):
                    continue
                hit = np.zeros(n, bool)
                hit[ix] = correct[ix]
                rows.append(
                    dict(
                        split="strict",
                        scope="call",
                        target=kind,
                        model=model,
                        threshold=cut,
                        n=len(ix),
                        events=hit.sum(),
                        rate=correct[ix].mean(),
                        prob=top[ix].mean(),
                        miss=len(ix) - hit.sum(),
                        early=int((~y["wait"][ix]).sum()),
                        onset=np.median(z["lead"][hit]) / 64 if hit.any() else np.nan,
                        time=np.median(z["when"][hit]) / 64 if hit.any() else np.nan,
                        **count(y, hit),
                    )
                )
                if model == "corridor" and ((kind == "held_side" and cut == 0.16) or (kind == "name" and cut == 0.10)):
                    for tag, flag in [
                        ("held", hit & y["held"]),
                        ("trade", hit & y["trade"]),
                        ("tie", ~hit & y["trade"] & y["tied"]),
                        ("lost", ~hit & y["kill"]),
                    ]:
                        subset = ix[flag[ix]]
                        if len(subset):
                            k = subset[np.argmax(top[subset])]
                            guess = slot(chosen[k]) if kind == "name" else ("T" if chosen[k] == 0 else "CT")
                            example(z, k, kind, tag, guess, top[k], ref[k, chosen[k]])
    observed = [
        ("trade", y["trade"]),
        ("no_trade", y["clean"]),
        ("held", y["held"]),
        ("held_traded", y["held"] & y["trade"]),
        ("level", y["tied"]),
        ("lost", y["swing"]),
    ]
    for tag, mask in observed:
        rows.append(dict(split="strict", scope="observed", target=tag, n=mask.sum(), **count(y, mask)))
    return rows


def main():
    z, f = sample()
    y = labels(z)
    forms, x, state = design(z, f)
    extra = routes(z, f)
    cv = plans(z)
    odds = clock(z, y, x, extra, cv)
    ranks = role(z, y, forms, extra, cv)
    values = retain(z, y, forms, state, extra, cv)
    rows = scoring(z, y, odds, ranks, values)
    rows += alerts(z, y, odds["strict"], ranks["strict"], values["strict"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lazulitecue.csv", index=False, float_format="%.10g")
    sel = (df.split == "strict") & (((df.scope == "all_side") & (df.target == "held")) | (df.scope == "timing"))
    print(
        df.loc[sel, ["scope", "target", "base", "model", "brier", "reference", "gain", "low", "high"]]
        .round(7)
        .to_string(index=False)
    )
    call = (df.scope == "call") & (df.model == "corridor")
    print(
        df.loc[call, ["target", "threshold", "n", "events", "rate", "prob", "onset", "time", "early"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
