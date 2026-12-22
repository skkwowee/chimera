"""Yarrow. From forecast turning to shooting outcomes.

Development only. Xenotime +32 tick decisions after a single opposing
gun kill. Same roster, active round, two or more living friendly players.
Each side gets its own forecast. No requirement of later survival or
contact. Friendly telemetry, basic estimated screen contacts accounting
for walls, smoke, scope and flash, anonymous player_sound step and
weapon_fire reports (1100 and 2000 units, interpolated 8-tick bins,
self excluded and in-range friendly emissions in a bin mask that channel).
No unseen identities or opponent geometry enter predictors. Proxies,
not proof of perception, communication or tactical intent.

Primary test. Name the earliest unique friendly gun discharger within
five seconds with at least one second to ANY new gun discharge or
opposing gun damage (Clean). Enemy shots after one second may precede
this action. No action, an earlier interruption, ties and short rounds
with no such event remain in the denominator. Compare Actual to Direct
by summed Brier across five friendly slots and none. Same fitted team
rate from probability of waiting times conditional chance of shooting.
All subsequent clocks start from decision unless otherwise stated.

Direct learns competitive actor softmax and logistic shooter outcomes
without the turn label. Actual also learns a signed turn distribution
given a clean event, then shooter softmax conditioned on turn and
conversion given shooter and turn. Fit conditional models on training
cases only. At test integrate all three possible turns per friendly slot,
up to 243 patterns, under conditionally independent turn probabilities.
Turn means yaw change of 12 to 150 degrees by 32 ticks after the decision,
or neither if outside this range, dead, unavailable or round ended.
Use realized turns only on training folds or as retrospective labels.
Logistic and softmax penalty 10, ridge turn probabilities penalty 40,
floor .005 before normalization. Keep anonymous slot order fixed.

Control removes signed report directions only from turn prediction.
Wrong uses another teammate's relative reports, Stale uses ticks 1 to 16
since the kill, Prior_mix forecasts shorter 16-tick turn probabilities
as substitutes. Peer cycles predicted distributions. Symmetric equalizes
positive and negative mass. Unconditional fits turns without restricting
to clean events. Choice_only keeps direct conversion. Convert_only keeps
direct role shares. Shortcut normalizes expected exponentiated scores
instead of averaging normalized shares. Team_turn jointly integrates
the event hazard from hypothetical team turns using unconditional turn
probabilities. Team_swap cycles them. Team_count also adjusts likelihoods
to match a direct ridge forecast of 0, 1, 2+ turning players (penalty 45,
team size and mean, max and min of individual features). Turn_count
compares this forecast with independent probabilities. Observed and
predicted there refer to the 2+ category. This tests a specific count
estimator, not independence in general.

Harm requires shooter to deal opposing gun HP before taking any since
pause, Contact just requires outgoing gun HP. Survive requires Contact
with shooter alive through the interval. Window for dealing damage
is shot to shot +64 ticks or earlier round end. Soon requires Clean in
ticks 64 to 127. Cue_then_fire adds turning toward the net side of
unambiguous lateral reports before shooting. Opposing signs cancel.
For this target Direct multiplies the direct actor forecast by the
unconditional turn probability. Parallel substitutes turn probability
given Clean. Posterior isolates turn prediction among known clean
shooters for retrospective diagnostics only.

Strict excludes teams, event and map. Teams permits the same map. Maps
holds out map alone. Gains are Brier reductions, intervals resample
series with predictions fixed. First takes earliest threshold per round
and side and scores highest name. Lead and global_lead are median seconds
to named shot and first shot among hits. First and Stages gains compare
observed and predicted. Stages reports toward turns and clean shooters
among first calls before requiring both. Switch compares name accuracy
at first disagreement. Secondary tests exploratory. Printed slots one
based, zero missing. Tick rate 64 Hz. Missing event time 999.
"""

import itertools

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from varisciteview16 import labels, logistic, ridge, softmax
from xenotimeview16 import clock32


def dataset():
    d = development()[0]
    b, forms = clock32(d)
    i = b["i"]
    j0, g = np.unique(2 * b["a"] + i // 5, return_inverse=True)
    size = np.bincount(g)
    start = size.cumsum() - size
    assert (size >= 2).all()
    r = b["r"][start]
    y = dict(r=r, tick=b["tick"][start], side=j0 % 2, slots=i, group=g, size=size, start=start, pos=np.arange(len(r)))
    live = np.zeros((len(r), 10), bool)
    live[g, i] = True
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    shot, hp = np.full((2, len(r)), 999)
    for h, (a, l) in enumerate(zip(lo, hi, strict=True)):
        _, tick, u, v, gun, kind, dmg = raw[a:l].T
        dt = tick - y["tick"][h]
        hit = (dt > 0) & (dt <= 320) & (gun == 1)
        shot[h] = dt[hit & (kind == 2)].min(initial=999)
        hp[h] = dt[hit & (kind == 0) & (u >= 0) & (v >= 0) & (u // 5 != v // 5) & (dmg > 0)].min(initial=999)
    y.update(wait=np.minimum(shot, hp) >= 64, first=shot, win=d.win.to_numpy(bool)[r] == (y["side"] == 0))
    labels(y, dict(live=live), raw)
    y["survive"] = y["clean"] & y["hit_survived"]
    y["harm"] = y["clean"] & y["hit_first"]
    y["soon"] = y["clean"] & (y["shoot"] < 128)
    y["contact"] = y["clean"] & (y["hit"] < 999)
    y["peer"] = start[g] + (np.arange(len(g)) - start[g] + 1) % size[g]
    x = forms["actual"].astype(float)
    # Check ordinal columns against named masks in the frozen clock helper.
    np.testing.assert_array_equal(x[:, 27], b["visible"])
    np.testing.assert_array_equal(x[:, 13], b["fire"])
    np.testing.assert_allclose(x[:, 24], b["near"])
    np.testing.assert_array_equal(x[:, -2:], b["sign"])
    np.testing.assert_array_equal(x[:, 1], size[g] / 5)
    # Add only legal pre-turn interactions to both estimators.
    carry = x[:, [5, 8, 12, 13, 27, 30, 31, 32]]
    # 28/29 are signed bearings of friendly and on-screen entities.
    orient = np.c_[x[:, 24], x[:, 28:30], x[:, 31], x[:, 16:20].sum(1), b["sign"]]
    interaction = np.c_[
        b["sign"] * orient[:, 0, None],
        b["sign"] * orient[:, 3, None],
        b["sign"] * orient[:, 4, None],
        carry[:, 0] * carry[:, 1],
        carry[:, 3] * carry[:, 4],
    ]
    y["orient"] = orient
    y["carry"] = carry
    y["x"] = np.c_[x, interaction]

    def pool(z):
        return np.add.reduceat(z, start, axis=0) / size[:, None]

    # Pool counts, recent activity and friendly views for the shared rate.
    context = np.c_[x[:, 5:14], x[:, 24:28], x[:, 30:-2]]
    y["rate"] = np.c_[
        x[start, :3],
        x[start, 4],
        np.maximum.reduceat(x[:, 3], start),
        pool(context),
        np.maximum.reduceat(context, start, axis=0),
    ]
    y["truth"] = b["side"].astype(int) + 1
    dy = b["sign"].sum(1)
    y["bearing"] = np.sign(dy).astype(int)
    y["turned"] = (y["bearing"] != 0) & (b["side"] == y["bearing"])
    y["short"] = b["short"].astype(int) + 1
    for k in ("sign", "fresh", "visible", "fire", "valid"):
        y[k] = b[k]
    print("teams", len(r), "survive", y["survive"].sum(), flush=True)
    return d, b, forms, y


def scenarios(y):
    # Evaluate the same model at each possible heading class.
    x = y["x"]
    result = []
    for k in [-1, 0, 1]:
        z = np.c_[np.full(len(x), abs(k)), y["orient"] * k, y["carry"] * abs(k)]
        result.append(np.c_[x, z])
    return np.stack(result, axis=1)


def integrate(y, weights, turns, hazard=None, count=None):
    # Joint mass for each possible shooter AND their own signed turn.
    # Sum products over the Cartesian product of eligible friendly roles.
    output = np.zeros_like(turns)
    for n in np.unique(y["size"]):
        groups = np.flatnonzero(y["size"] == n)
        slots = y["start"][groups, None] + np.arange(n)
        combinations = np.array(list(itertools.product(range(3), repeat=n)))
        for chunk in np.array_split(slots, len(slots) // 600 + 1):
            if not len(chunk):
                continue
            row = chunk[:, None, :]
            state = combinations[None, :, :]
            likelihood = turns[row, state].prod(2)
            bands = np.minimum((combinations != 1).sum(1), 2)
            if count is not None:
                for size in range(3):
                    slots_in_band = bands == size
                    mass = likelihood[:, slots_in_band].sum(1)
                    likelihood[:, slots_in_band] *= (count[y["group"][chunk[:, 0]], size] / mass)[:, None]
                np.testing.assert_allclose(likelihood.sum(1), 1, atol=1e-7)
            if hazard is not None:
                for conditional in hazard:
                    logit = conditional[row, state].sum(2)
                    likelihood /= 1 + np.exp(-logit.clip(-20, 20))
            choice = weights[row, state]
            share = likelihood[:, :, None] * choice / choice.sum(2, keepdims=True)
            for k in range(3):
                output[chunk, k] = (share * (state == k)).sum(1)
    total = np.bincount(y["group"], output.sum(1))
    if hazard is None:
        np.testing.assert_allclose(total, 1, atol=1e-8)
    else:
        assert total.max() <= 1.000001
    return output


def bernoulli(x, labels, test, coefs=False):
    reg = np.eye(x.shape[1]) * 10
    reg[0, 0] = 0
    out = []
    for target in labels.T:
        w = np.zeros(x.shape[1])
        for _ in range(5):
            p = 1 / (1 + np.exp(-(x @ w).clip(-20, 20)))
            w -= np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + reg, x.T @ (p - target) + reg @ w)
        out.append(w if coefs else 1 / (1 + np.exp(-(test @ w).clip(-20, 20))))
    return np.stack(out, axis=-1)


def models(d, forms, y):
    r, g, i = y["r"], y["group"], y["slots"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    clean = y["clean"]
    response = np.c_[y["survive"], y["harm"], y["contact"], y["soon"]].astype(float)[g]
    x, rate = y["x"], y["rate"]
    target = np.eye(3)[y["truth"]]
    z = scenarios(y)
    select = z[np.arange(len(g)), y["truth"]]
    hit = y["actor"][g] == i
    # Training aggregate of realized turns. Only counterfactual combinations
    # enter the corresponding rate logits on held rows.
    extra = z[:, :, x.shape[1] :]
    team = np.c_[rate, np.add.reduceat(select[:, x.shape[1] :], y["start"], axis=0) / y["size"][:, None]]
    predictions = {}
    for key in ["actual", "control", "stale", "wrong", "prior_mix", "unconditional"]:
        labels = target if key != "prior_mix" else np.eye(3)[y["short"]]
        train = clean[g] if key != "unconditional" else g >= 0
        u = forms.get(key, forms["actual"])
        estimates = ridge(u, labels, train, b[g], folds, 40, True)
        predictions[key] = {}
        for split, p in estimates.items():
            q = p.clip(0.005, 1)
            predictions[key][split] = q / q.sum(1, keepdims=True)
    count = np.minimum(np.bincount(g, y["truth"] != 1), 2).astype(int)
    means = np.add.reduceat(x, y["start"], axis=0) / y["size"][:, None]
    agg = np.c_[
        np.ones(len(r)),
        np.eye(6)[y["size"]][:, 2:],
        means,
        np.maximum.reduceat(x, y["start"], axis=0),
        np.minimum.reduceat(x, y["start"], axis=0),
    ]
    count_fit = ridge(agg, np.eye(3)[count], r >= 0, b, folds, 45, True)
    for split, lst in folds.items():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
        mass = np.zeros(len(r))
        before = np.zeros(len(i))
        odds = np.zeros((len(i), 3))
        plain = np.zeros((len(i), 4))
        conditional = np.zeros((len(i), 3, 4))
        gating = np.zeros((2, len(i), 3))
        for train, test in lst:
            tr, te = train[b], test[b]
            mask = (tr & clean)[g]
            held = te[g]
            mass[te] = logistic(rate, tr, y["wait"], te) * logistic(rate, tr & y["wait"], clean, te)
            for j, (idx, outcome) in enumerate(((tr, y["wait"]), (tr & y["wait"], clean))):
                w = bernoulli(team[idx], outcome[idx, None], None, True)[:, 0]
                base = rate @ w[: rate.shape[1]]
                gating[j, held] = (base[g[held], None] + extra[held] @ w[rate.shape[1] :]) / y["size"][g[held], None]
            before[held] = x[held] @ softmax(x, g, hit, mask)
            odds[held] = z[held] @ softmax(select, g, hit, mask)
            fit = mask & hit
            plain[held] = bernoulli(x[fit], response[fit], x[held])
            conditional[held] = bernoulli(select[fit], response[fit], z[held])
        v = np.exp(before.clip(-20, 20))
        share = v / np.bincount(g, v)[g]
        direct = mass[g] * share
        result = dict(direct=np.c_[direct, direct[:, None] * plain])
        weight = np.exp(odds.clip(-20, 20))
        q = {k: v[split] for k, v in predictions.items()}
        q["peer"] = q["actual"][y["peer"]]
        q["symmetric"] = q["actual"].copy()
        q["symmetric"][:, [0, 2]] = q["symmetric"][:, [0, 2]].mean(1, keepdims=True)
        if split != "strict":
            q = {k: q[k] for k in ("actual", "control", "peer", "unconditional")}
        turns = {}
        for key, p in q.items():
            joint = integrate(y, weight, p) * mass[g, None]
            turns[key] = joint
            shot = joint.sum(1)
            downstream = (joint[:, :, None] * conditional).sum(1)
            result[key] = np.c_[shot, downstream]
            if key == "actual":
                result["choice_only"] = np.c_[shot, shot[:, None] * plain]
                result["convert_only"] = np.c_[direct, direct[:, None] * downstream / np.maximum(shot[:, None], 1e-9)]
                unnormalized = (weight * p).sum(1)
                shortcut = mass[g] * unnormalized / np.bincount(g, unnormalized)[g]
                result["shortcut"] = np.c_[shortcut, shortcut[:, None] * downstream / np.maximum(shot[:, None], 1e-9)]
        calibrated = count_fit[split].clip(0.005, 1)
        calibrated /= calibrated.sum(1, keepdims=True)
        p0 = q["unconditional"][:, 1]
        none = np.multiply.reduceat(p0, y["start"])
        one = none * np.add.reduceat((1 - p0) / p0, y["start"])
        q["count"] = calibrated
        q["independent"] = np.c_[none, one, 1 - none - one]
        for name, p in [
            ("team_turn", q["unconditional"]),
            ("team_swap", q["unconditional"][y["peer"]]),
            ("team_count", q["unconditional"]),
        ]:
            joint = integrate(y, weight, p, hazard=gating, count=calibrated if name == "team_count" else None)
            turns[name] = joint
            result[name] = np.c_[joint.sum(1), (joint[:, :, None] * conditional).sum(1)]
        print("fit", split, flush=True)
        yield split, result, q, turns


def pack(y, z, truth):
    g, i = y["group"], y["slots"]
    r = y["r"]
    mat = np.full((len(r), 5), -1.0)
    mat[g, i % 5] = z
    value = mat.max(1)
    chosen = mat.argmax(1) + 5 * y["side"]
    weight = np.bincount(g, z)
    assert weight.max() < 1.000001 and z.min() >= 0
    loss = np.bincount(g, (z - truth) ** 2) + (weight - np.bincount(g, truth)) ** 2
    return loss, value, chosen


def evaluate(d, y, split, models, q, turns, rows):
    g, i, r = y["group"], y["slots"], y["r"]
    key = 2 * r + y["side"]
    ix = np.arange(len(g))
    inverse = np.zeros((len(r), 10), int)
    inverse[g, i] = ix
    all_rows = r >= 0
    masks = {"all": all_rows}
    signed = y["bearing"] != 0
    for col, channel in enumerate(["step", "gun"]):
        report = y["sign"][:, col] != 0
        if split == "strict":
            masks[channel] = np.bincount(g, report) > 0
            masks["fresh_" + channel] = np.bincount(g, y["fresh"][:, col]) > 0
    if split == "strict":
        masks.update(silent=np.bincount(g, y["visible"] | y["fire"]) == 0, larger=y["size"] >= 3, dual=y["size"] == 2)
    stats = {name: bootstrap(d, r[mask]) for name, mask in masks.items()}
    direction = y["bearing"] + 1
    count = np.minimum(np.bincount(g, y["truth"] != 1), 2).astype(int)
    actual_count = np.eye(3)[count]
    for scope, mask in masks.items():
        a = ((actual_count - q["count"]) ** 2).sum(1)
        other = ((actual_count - q["independent"]) ** 2).sum(1)
        rows.append(
            dict(
                split=split,
                test="turn_count",
                scope=scope,
                task="turn",
                model="count",
                ref="independent",
                n=mask.sum(),
                obs=(count[mask] == 2).mean(),
                pred=q["count"][mask, 2].mean(),
                brier=a[mask].mean(),
                **stats[scope]((other - a)[mask]),
            )
        )
    for col, task in enumerate(["clean", "survive", "harm", "contact", "soon", "cue_then_fire"]):
        if task == "cue_then_fire":
            predictions = {k: t[ix, direction] * signed for k, t in turns.items()}
            predictions["direct"] = models["direct"][:, 0] * q["unconditional"][ix, direction] * signed
            predictions["parallel"] = models["direct"][:, 0] * q["actual"][ix, direction] * signed
            truth = y["clean"][g] & (i == y["actor"][g]) & y["turned"]
        else:
            predictions = {name: p[:, col] for name, p in models.items()}
            truth = y[task][g] & (i == y["actor"][g])
        task_event = np.bincount(g, truth) > 0
        who = np.where(task_event, y["actor"], -1)
        scores = {k: pack(y, z, truth) for k, z in predictions.items()}
        for scope, mask in masks.items():
            if scope != "all" and task not in ("clean", "survive"):
                continue
            for name, (loss, value, chosen) in scores.items():
                if scope != "all" and name not in ("actual", "direct"):
                    continue
                if split != "strict" and name not in ("actual", "direct", "control", "peer", "team_turn", "team_count"):
                    continue
                hit = who == chosen
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="forecast",
                        task=task,
                        model=name,
                        ref="direct",
                        n=mask.sum(),
                        count=task_event[mask].sum(),
                        hits=hit[mask].sum(),
                        obs=hit[mask].mean(),
                        pred=value[mask].mean(),
                        brier=loss[mask].mean(),
                        **stats[scope]((scores["direct"][0] - loss)[mask]),
                    )
                )
            if scope == "all":
                for ref in ("control", "peer", "stale", "wrong", "symmetric", "shortcut", "parallel"):
                    if ref not in scores:
                        continue
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            test="compare",
                            task=task,
                            model="actual",
                            ref=ref,
                            n=mask.sum(),
                            **stats[scope]((scores[ref][0] - scores["actual"][0])[mask]),
                        )
                    )
                for ref in ["actual", "unconditional", "team_swap", "team_count"]:
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            test="gate",
                            task=task,
                            model="team_turn",
                            ref=ref,
                            n=mask.sum(),
                            **stats[scope]((scores[ref][0] - scores["team_turn"][0])[mask]),
                        )
                    )
        if task in ("harm", "contact"):
            continue
        for model in ["direct", "actual", "team_turn"]:
            _, value, chosen = scores[model]
            correct = who == chosen
            idx = inverse[np.arange(len(r)), chosen]
            for cut in dict(clean=[0.15, 0.20, 0.25], survive=[0.10, 0.15], soon=[0.08], cue_then_fire=[0.05, 0.10])[
                task
            ]:
                ids = first(key, y["tick"], value, value >= cut)
                if len(ids) < 15:
                    continue
                hit = ids[correct[ids]]
                rows.append(
                    dict(
                        split=split,
                        test="first",
                        scope="all",
                        task=task,
                        model=model,
                        cut=cut,
                        n=len(ids),
                        available=len(np.unique(key)),
                        hits=len(hit),
                        false=len(ids) - len(hit),
                        early=(~y["wait"][ids]).sum(),
                        obs=correct[ids].mean(),
                        pred=value[ids].mean(),
                        lead=np.median(y["shoot"][hit]) / 64 if len(hit) else None,
                        global_lead=np.median(y["first"][hit]) / 64 if len(hit) else None,
                        reacted=y["turned"][idx[hit]].sum(),
                        hp=y["contact"][hit].sum(),
                        survived=y["survive"][hit].sum(),
                        won=y["win"][hit].sum(),
                        **bootstrap(d, r[ids])(correct[ids] - value[ids]),
                    )
                )
                if task == "cue_then_fire" and cut == 0.05:
                    toward = y["turned"][idx[ids]]
                    shot = y["clean"][ids] & (chosen[ids] == y["actor"][ids])
                    rows.append(
                        dict(
                            split=split,
                            test="stages",
                            scope="all",
                            task=task,
                            model=model,
                            cut=cut,
                            n=len(ids),
                            count=shot.sum(),
                            reacted=toward.sum(),
                            hits=(toward & shot).sum(),
                            obs=toward.mean(),
                            pred=q["unconditional"][idx[ids], direction[idx[ids]]].mean(),
                            **bootstrap(d, r[ids])(toward - q["unconditional"][idx[ids], direction[idx[ids]]]),
                        )
                    )
                if split == "strict" and model == "actual" and (task, cut) in [("clean", 0.2), ("cue_then_fire", 0.05)]:
                    for subset in [hit[y["survive"][hit]], ids[~correct[ids]]]:
                        for a in subset[np.argsort(-value[subset])[:2]]:
                            m = d.iloc[r[a]]
                            k = idx[a]
                            print(
                                "example",
                                task,
                                m["map"],
                                m["round"],
                                r[a],
                                y["tick"][a],
                                chosen[a] + 1,
                                value[a],
                                "step,gun,view,turn,actual,first,own,hit,death,win",
                                y["sign"][k],
                                y["visible"][k],
                                y["truth"][k] - 1,
                                y["actor"][a] + 1,
                                y["first"][a],
                                y["shoot"][a],
                                y["hit"][a],
                                y["death"][a],
                                y["win"][a],
                            )
        if task == "clean":
            direct = scores["direct"][2]
            _, v, z = scores["actual"]
            ids = first(key, y["tick"], v, direct != z)
            rows.append(
                dict(
                    split=split,
                    test="switch",
                    scope="all",
                    task=task,
                    n=len(ids),
                    hits=(z[ids] == who[ids]).sum(),
                    count=(direct[ids] == who[ids]).sum(),
                    **bootstrap(d, r[ids])((z[ids] == who[ids]).astype(float) - (direct[ids] == who[ids])),
                )
            )
    # Only diagnostic. Which way did a known first clean shooter turn?
    actual = np.eye(3)[y["truth"]]
    shooter = y["clean"][g] & (i == y["actor"][g])
    posterior = turns["actual"] / np.maximum(turns["actual"].sum(1, keepdims=True), 1e-12)
    for scope, mask in {"all": shooter, "lateral": shooter & signed}.items():
        for ref in ["actual", "unconditional", "control"]:
            loss = ((posterior - actual) ** 2).sum(1)
            prior = ((q[ref] - actual) ** 2).sum(1)
            rows.append(
                dict(
                    split=split,
                    test="posterior",
                    scope=scope,
                    task="turn",
                    model="actual",
                    ref=ref,
                    n=mask.sum(),
                    brier=loss[mask].mean(),
                    **bootstrap(d, r[g[mask]])((prior - loss)[mask]),
                )
            )


if __name__ == "__main__":
    d, b, forms, y = dataset()
    rows = []
    for result in models(d, forms, y):
        evaluate(d, y, *result, rows)
    pd.DataFrame(rows).to_csv(OUT / "yarrowview.csv", index=False, float_format="%.8f")
