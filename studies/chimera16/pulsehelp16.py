"""Do helper actions following a potential cue forecast a timely trade?

Strict apexhelp16 endpoints and eligibility forecasts. Forecast at each
regular development preplant pause. Orient each possible match from the
hypothetical killer i to opponent j. Consider every living teammate h of
j as a potential responder. Use two historical anchors, ages 32 and 64
ticks. At each anchor, prior shots and steps are in ages A..A+31.
Potential sight uses static rays, FOV, flash and smoke at A. Step reach
uses the last recorded step per 32-tick bin with interpolated listener
position against the demo radius. For gunfire we only know the event and
separation; there is no listener-specific receipt. Hidden means no sampled
potential sight at either end of a cue bin. No audio obstruction model,
intent inference or assumption that any cue was actually perceived.

Measure action from the anchor to A-24 ticks. The control interval
runs from A+56 to A+32, ending before the cue bin. Both intervals
use a fixed source location at the anchor and 8 Hz replay poses.
All action periods end at least eight ticks before the forecast.
Turn is change in cosine alignment to a fixed horizontal bearing,
approach is signed distance along it scaled by 90, speed is path chord
divided by 90 and fired indicates any firearm discharge. Relay means
that j had possible sight while h did not. No callout data is present.

Keep the first-kill priors and timing mass frozen. Fit conditional
helper softmaxes independently on the two training branches, and
integrate both for reply. All development folds exclude both teams,
tournament and map. Base reproduces apexhelp angle. Distance adds
historical separation, place adds prior step activity, cue adds
proxies, silent omits audio and blind omits explicit visual terms.
Ear cycles which living helper receives step reach. Marginal adds
pre and post movement/firing summaries without cue interactions.
Movement omits the cues. Actual adds each cue times each response.
Pre substitutes prior actions. Wrong rotates the helper response,
rival uses another living opponent's bearing where available.

Timely and remaining are diagnostic splits conditioning on qualifying
kills and remaining credits. Any scores whether a qualifying response
occurs. Identity and top_error condition further on an actual response.
Choice excludes lone helpers. Joint is four helpers plus none. Advance
scores sum over all directed pairs per pause. Positive gains mean lower
Brier or fewer errors. Fixed-prediction intervals resample whole series
or events. Matched actions compare the realized responder with other
eligible teammates sharing the same cue in the same bin, descriptively.
First alerts are chronological, once per rule per round. Trade requires
one second before the first kill. Reply requires one second before the
response. Prior_contact and prior_kill count correct warnings meeting a
one-second lead to those events. Named rows also require the helper.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from apexhelp16 import actors, forecasts, labels
from braidcover16 import norm
from commitstrict16 import compare
from firstrike16 import I, J
from gapfresh16 import rotate
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts
from latticehelp16 import HELP, gather
from latticekill16 import targets
from scipy.special import softmax
from triggerrank16 import fit
from volleyfirst16 import folds


def firearms(d):
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 2] >= 0) & (log[:, 5] == 2) & (log[:, 4] > 0)]
    fired = np.zeros((len(d), 10, 121), bool)
    for (s, name), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{name}.npz")["rounds"]
        for rnd, part in d.iloc[ix].groupby("round").indices.items():
            r = ix[part]
            a, b = np.searchsorted(log[:, 0], [r.min(), r.min() + 1])
            e = log[a:b]
            cut = bounds[rnd - 1, 0] + 64 * d.seconds.to_numpy(int)[r]
            age = cut[:, None] - e[:, 1]
            u, v = np.where((age >= 1) & (age <= 120))
            fired[r[u], e[v, 2], age[u, v]] = True
    return fired


def action(begin, end, fixed, fire):
    delta = fixed[:, :, :2] - begin[:, :, :2]
    unit = delta / norm(delta).clip(min=1)[:, :, None]

    def facing(x):
        yaw = np.deg2rad(x[:, :, 3])
        return np.cos(yaw) * unit[:, :, 0] + np.sin(yaw) * unit[:, :, 1]

    turn = facing(end) - facing(begin)
    travel = end[:, :, :2] - begin[:, :, :2]
    approach = (travel * unit).sum(2) / 90
    return np.stack([turn, approach, norm(travel) / 90, fire], axis=2).astype("f")


def measures(d, h, r):
    live = h[r, -1, :, 5] > 0
    alternate = rotate(live)[:, J]
    q = np.arange(len(r))[:, None]
    with np.load(OUT / "demosound-local.npz") as z:
        events = z["events"][r, -4:, :, 1]
        available = events[:, :-1, :, 0].any((1, 2))
    within = steps(h, r, events) > 0
    seen = np.load(OUT / "pastview-local.npz")["possible"][r]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r]
    shots = firearms(d)[r]
    bank = []
    for a in (32, 64):
        index = 8 - a // 32
        sight = seen[:, index, I, J]
        before = seen[:, index - 1, I, J]
        hidden = ~sight & ~before
        step = within[:, index - 5, J, I] & hidden
        shot = shots[:, J, a : a + 32].any(2) & hidden
        distance = norm(pose[:, 16 - a // 8, I, :3] - pose[:, 16 - a // 8, J, :3])
        prox = np.exp(-distance / 1200)
        cue = np.stack([sight, step, shot, before, prox], axis=-1).astype("f")
        old = pose[:, 16 - (a + 56) // 8, I]
        mid = pose[:, 16 - (a + 32) // 8, I]
        anchor = pose[:, 16 - a // 8, I]
        later = pose[:, 16 - (a - 24) // 8, I]
        fixed = pose[:, 16 - a // 8, J]
        wrong = pose[q, 16 - a // 8, alternate]
        reply = shots[:, I, a - 24 : a].any(2)
        earlier = shots[:, I, a + 32 : a + 56].any(2)
        pre = action(old, mid, fixed, earlier)
        post = action(anchor, later, fixed, reply)
        rival = action(anchor, later, wrong, reply)
        bank.append((cue, pre, post, rival))
    out = dict(zip(("cue", "pre", "post", "rival"), [np.stack(v, 2) for v in zip(*bank, strict=True)]))
    out["available"] = available
    return out


def groups(g, row, e):
    r = row[:, None]
    src = I[e, None]
    helper = HELP[e]
    line = 5 * helper + src % 5
    mask = g["live"][r, helper]
    cue = g["sensory"]["cue"][r, line]
    see, step, shot, before, near = np.moveaxis(cue, -1, 0)
    # Relay is sight by the primary teammate but not this helper.
    pair = 5 * J[e, None] + src % 5
    relay = g["sensory"]["cue"][r, pair, :, 0] * (1 - see)
    obs = g["sensory"]["post"][r, line]
    pre = g["sensory"]["pre"][r, line]
    alt = g["sensory"]["rival"][r, line]

    def mean(v):
        return v.mean(2)

    exposure = np.stack(
        [
            mean(see),
            mean(step),
            mean(shot),
            mean(relay),
            mean(before),
            mean(see * (1 - before)),
            mean(shot * near),
            mean(step * near),
            mean(near),
            g["sensory"]["available"][r] * np.ones_like(mask),
        ],
        axis=2,
    ).astype("f")
    # Marginal history is shared across response tests.
    neutral = np.concatenate([exposure, mean(obs), mean(pre), mean(abs(obs - pre))], axis=2)
    perm = np.broadcast_to(np.arange(4), mask.shape)
    for lag in (3, 2, 1):
        take = (np.arange(4) + lag) % 4
        perm = np.where(mask[:, take], take, perm)
    broken = obs[np.arange(len(row))[:, None], perm]

    def block(action):
        return np.concatenate([mean(x[:, :, :, None] * action) for x in (see, step, shot, relay)], axis=2)

    v = block(obs)

    def add(x):
        return np.concatenate([neutral, x], axis=2)

    mis = step[np.arange(len(row))[:, None], perm]
    ear = exposure.copy()
    ear[:, :, 1] = mean(mis)
    ear[:, :, 7] = mean(mis * near)
    test = dict(
        distance=exposure[:, :, 8:9],
        place=exposure[:, :, 8:],
        movement=neutral[:, :, 8:],
        blind=exposure[:, :, [1, 2, 6, 7, 8, 9]],
        silent=exposure[:, :, [0, 3, 4, 5, 8, 9]],
        nostep=np.delete(exposure, [1, 7], axis=2),
        ear=ear,
        cue=exposure,
        marginal=neutral,
        visual=add(v[:, :, :4]),
        audio=add(v[:, :, 4:12]),
        actual=add(v),
        pre=add(block(pre)),
        wrong=add(block(broken)),
        rival=add(block(alt)),
    )
    return (
        mask,
        test,
        dict(
            sight=see.any(2),
            step=step.any(2),
            shot=shot.any(2),
            relay=relay.any(2),
            auditory=(shot + step).any(2),
            pre=pre,
            post=obs,
            cue=np.stack([see, step, shot, relay], axis=3),
        ),
    )


def fitall(d, t, g, z):
    r = t["r"]
    row, e = np.where(z["credit"])
    valid, mat = actors(g, row, e)
    mask, add, c = groups(g, row, e)
    np.testing.assert_array_equal(valid[:, :4], mask)
    y = z["reply"][row, e]
    target = np.column_stack([(HELP[e] == z["other"][row, e, None]) & y[:, None], ~y])
    timed = z["eligible"][row, e]
    assert not (target & ~valid).any()
    base = mat["angle"]
    _, splits = folds(d, r, len(load_forecasts()[0]), "strict")

    def refit(item):
        late, key = item
        x = base if key == "base" else np.concatenate([base, np.pad(add[key], ((0, 0), (0, 1), (0, 0)))], 2)
        coef = np.full((len(r), x.shape[2]), np.nan, dtype="f")
        for a, b in splits:
            sel = a[row] & (timed == late)
            coef[b] = fit(x[sel], valid[sel], target[sel], prior=np.zeros(x.shape[2]))
        assert np.isfinite(coef).all()
        p = softmax(np.where(valid, np.einsum("ijk,ik->ij", x, coef[row]), -np.inf), axis=1)
        print(key, late, ((p - target) ** 2).sum(1)[timed == late].mean(), flush=True)
        return item, coef

    jobs = [(late, key) for late in (True, False) for key in ["base", *add]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        coef = dict(pool.map(refit, jobs))
    return coef, dict(row=row, e=e, alive=mask, hits=y, timed=timed, target=target, **c)


def project(t, g, coef):
    with np.load(OUT / "apexhelp-local.npz") as a:
        np.testing.assert_array_equal(t["r"], a["r"])
        mass = a["any"]
        late = a["conditional"]
        fast = a["late_response"]
    incidence = forecasts(t["r"])[0]
    row, e = np.where(incidence > 0)
    out = {name: np.zeros_like(late) for name in coef}
    for low in range(0, len(row), 11000):
        r = row[low : low + 11000]
        k = e[low : low + 11000]
        valid, mat = actors(g, r, k)
        _, add, _ = groups(g, r, k)
        x = mat["angle"]
        for key in ["base", *add]:
            vals = x if key == "base" else np.concatenate([x, np.pad(add[key], ((0, 0), (0, 1), (0, 0)))], axis=2)
            for group in (False, True):
                name = (group, key)
                score = np.einsum("ijk,ik->ij", vals, coef[name][r])
                out[name][r, k] = softmax(np.where(valid, score, -np.inf), axis=1)[:, :4]
    np.testing.assert_allclose(out[True, "base"], late, atol=3e-6)
    np.testing.assert_allclose(out[False, "base"], fast, atol=3e-6)
    return out, mass, incidence - mass


def contrast(frame, z, c, dist, mass, other):
    # Conditioning on actual credits is exclusively retrospective.
    # Prospective terms include every pause even where nothing happens.
    records = []
    tests = [
        ("base", "distance"),
        ("distance", "place"),
        ("place", "movement"),
        ("movement", "marginal"),
        ("base", "cue"),
        ("place", "cue"),
        ("silent", "cue"),
        ("blind", "cue"),
        ("nostep", "cue"),
        ("ear", "cue"),
        ("cue", "marginal"),
        ("marginal", "visual"),
        ("marginal", "audio"),
        ("marginal", "actual"),
        ("pre", "actual"),
        ("wrong", "actual"),
        ("rival", "actual"),
        ("base", "actual"),
    ]

    def paired(section, task, f, loss, positives, scope="all"):
        for ref, name in tests:
            a = loss[ref]
            b = loss[name]
            delta = a - b
            records.append(
                dict(
                    section=section,
                    scope=scope,
                    task=task,
                    n=len(f),
                    events=positives,
                    model=name,
                    reference=ref,
                    base=a.mean(),
                    score=b.mean(),
                    gain=delta.mean(),
                    **compare(f, delta, np.full(len(f), 1 / len(f))),
                )
            )

    names = [name for group, name in dist if group]
    for late, section in [(True, "timely"), (False, "remaining")]:
        sub = c["timed"] == late
        r, e = c["row"][sub], c["e"][sub]
        truth = c["target"][sub, :4]
        yes = truth.any(1)
        fr = frame.iloc[r]
        eligible = c["alive"][sub].sum(1) >= 2
        helper = {k: dist[late, k][r, e].astype(float) for k in names}
        prob = {k: p.sum(1) for k, p in helper.items()}
        anyloss = {k: (yes - p) ** 2 for k, p in prob.items()}
        idloss = {k: anyloss[k] + ((p - truth) ** 2).sum(1) for k, p in helper.items()}
        paired(section, "any", fr, anyloss, yes.sum())
        paired(section, "joint", fr, idloss, yes.sum())
        for scope, sel in [("all", yes), ("choice", yes & eligible)]:
            held = truth[sel]
            choice = {k: p[sel] / prob[k][sel, None] for k, p in helper.items()}
            assert all(np.isfinite(v).all() for v in choice.values())
            score = {k: ((p - held) ** 2).sum(1) for k, p in choice.items()}
            error = {k: (~held[np.arange(len(held)), p.argmax(1)]).astype(float) for k, p in choice.items()}
            paired(section, "identity", fr[sel], score, len(held), scope)
            paired(section, "top_error", fr[sel], error, len(held), scope)
        for cue in ["sight", "step", "shot", "relay"]:
            sel = (c[cue][sub] & c["alive"][sub]).any(1)
            errors = {k: p[sel] for k, p in idloss.items()}
            for ref, k in (("base", "cue"), ("marginal", "actual")):
                u = errors[ref]
                v = errors[k]
                records.append(
                    dict(
                        section=section,
                        scope=cue,
                        task="joint",
                        model=k,
                        reference=ref,
                        n=len(u),
                        events=yes[sel].sum(),
                        base=u.mean(),
                        score=v.mean(),
                        gain=(u - v).mean(),
                        **compare(fr[sel], u - v, np.full(len(u), 1 / len(u))),
                    )
                )
    for endpoint in ("clean", "trade", "reply", "helper"):
        loss = {}
        for name in names:
            q = dist[True, name]
            if endpoint == "helper":
                prob = mass[:, :, None] * q
                row, e = np.where(z["trade"])
                code = (HELP[e] == z["other"][row, e, None]).argmax(1)
                inc = (prob**2).sum((1, 2))
                np.add.at(inc, row, 1 - 2 * prob[row, e, code])
                loss[name] = inc + ((prob.sum(2) - z["trade"]) ** 2).sum(1)
            else:
                p = mass * q.sum(2)
                if endpoint == "reply":
                    p += other * dist[False, name].sum(2)
                elif endpoint == "clean":
                    p = mass - p
                loss[name] = ((p - z[endpoint]) ** 2).sum(1)
        paired("advance", endpoint, frame, loss, z["trade" if endpoint == "helper" else endpoint].sum())
    return records


def actions(frame, c):
    # Retrospective same-source comparisons. For each realized response,
    # take the most recent bin in which the named helper AND at least
    # one other eligible teammate had the same cue. Compare changes
    # versus the mean of the other eligible listeners in that bin.
    rows = []
    for idx, name in enumerate(("sight", "step", "shot", "relay")):
        flag = (c["cue"][:, :, :, idx] > 0) & c["alive"][:, :, None]
        actual = c["target"][:, :4]
        select = (actual[:, :, None] & flag).any(1) & (flag.sum(1) >= 2)
        keep = select.any(1)
        n = len(c["row"])
        for delayed in (True, False):
            condition = c["timed"] == delayed
            mask = flag & condition[:, None, None]
            rows.append(
                dict(
                    section="coverage",
                    scope=name,
                    task="timely" if delayed else "remaining",
                    n=condition.sum(),
                    events=(condition & c["hits"]).sum(),
                    eligible=mask.any((1, 2)).sum(),
                    listeners=mask.any(2).sum(),
                    responding=(actual & mask.any(2)).sum(),
                    shared=(keep & condition).sum(),
                )
            )
        if not keep.any():
            continue
        age = select.argmax(1)
        other = flag[np.arange(n), :, age] & ~actual
        weight = actual - other / other.sum(1, keepdims=True).clip(min=1)
        times = {}
        for part in ("pre", "post"):
            value = c[part][np.arange(n), :, age]
            times[part] = (weight[:, :, None] * value).sum(1)[keep]
        for k, measure in enumerate(("turn", "approach", "speed", "fired")):
            a = times["pre"][:, k]
            b = times["post"][:, k]
            info = compare(frame.iloc[c["row"][keep]], b - a, np.full(len(a), 1 / len(a))) if len(a) >= 15 else {}
            rows.append(
                dict(
                    section="matched_action",
                    scope=name,
                    task=measure,
                    n=len(a),
                    pre_difference=a.mean(),
                    post_difference=b.mean(),
                    change=(b - a).mean(),
                    **info,
                )
            )
    return rows


def alerts(frame, g, z, pred, mass, other):
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    n = len(frame)
    rows = []
    for name in ("base", "place", "cue", "marginal", "actual", "pre", "wrong"):
        strict = pred[True, name] * mass[:, :, None]
        reply = strict + pred[False, name] * other[:, :, None]
        for task, scores, cuts in [
            ("clean", mass - strict.sum(2), (0.15, 0.20)),
            ("trade", strict.sum(2), (0.05, 0.10)),
            ("reply", reply.sum(2), (0.05, 0.10)),
            ("named_trade", strict, (0.025, 0.05)),
            ("named_reply", reply, (0.025, 0.05)),
        ]:
            specific = scores.ndim == 3
            p = scores.reshape(n, -1)
            choice = p.argmax(1)
            peak = p[np.arange(n), choice]
            e = choice // 4 if specific else choice
            target = task.removeprefix("named_")
            hit = z[target][np.arange(n), e]
            if specific:
                helper = HELP[e, choice % 4]
                hit &= z["other"][np.arange(n), e] == helper
            for threshold in cuts:
                u = np.flatnonzero(peak >= threshold)
                u = u[np.lexsort((sec[u], rd[u]))]
                a = u[np.unique(rd[u], return_index=True)[1]]
                if not len(a):
                    continue
                good = a[hit[a]]
                contact = z["start"][good, e[good]]
                kill = z["kill"][good, e[good]]
                resolved = z["back"][good, e[good]] if target == "reply" else kill
                assert (resolved >= 64).all()
                recent = {}
                if specific:
                    line = 5 * helper[good] + I[e[good]] % 5
                    clues = g["sensory"]["cue"][good, line, :, :3] > 0
                    recent = dict(
                        sight=clues[:, :, 0].any(1).sum(),
                        step=clues[:, :, 1].any(1).sum(),
                        shot=clues[:, :, 2].any(1).sum(),
                    )
                    if name == "actual" and threshold == 0.025:
                        cand = good[clues.any((1, 2)) & (contact >= 64)]
                        if len(cand):
                            q = cand[peak[cand].argmax()]
                            l = 5 * helper[q] + I[e[q]] % 5
                            print(
                                task,
                                frame.iloc[q][["series", "demo", "round", "seconds"]].tolist(),
                                I[e[q]],
                                J[e[q]],
                                helper[q],
                                peak[q],
                                z["start"][q, e[q]],
                                z["kill"][q, e[q]],
                                z["back"][q, e[q]],
                                g["sensory"]["cue"][q, l],
                                g["sensory"]["post"][q, l],
                                flush=True,
                            )
                rows.append(
                    dict(
                        section="first",
                        task=task,
                        model=name,
                        n=len(a),
                        events=len(good),
                        expected=peak[a].sum(),
                        false_calls=len(a) - len(good),
                        threshold=threshold,
                        precision=hit[a].mean(),
                        rounds=np.unique(rd).size,
                        prior_contact=(contact >= 64).sum(),
                        prior_kill=(kill >= 64).sum(),
                        median_seconds=np.median(resolved) / 64 if len(good) else np.nan,
                        **recent,
                    )
                )
    return rows


def main():
    d, h = development()[:2]
    t = targets()
    z = labels(d, t)
    g = gather(h, t)
    g["sensory"] = measures(d, h, t["r"])
    coef, c = fitall(d, t, g, z)
    frame = d.iloc[t["r"]].reset_index(drop=True)
    records = actions(frame, c)
    pred, mass, other = project(t, g, coef)
    records += contrast(frame, z, c, pred, mass, other)
    records += alerts(frame, g, z, pred, mass, other)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "pulsehelp.csv", index=False, float_format="%.10g")
    print(
        df.query('section=="advance" and task=="reply"')[
            ["reference", "model", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    print(
        df.query('section=="first" and model=="actual"')[
            ["task", "threshold", "n", "events", "expected", "prior_contact", "prior_kill", "sight", "step", "shot"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
