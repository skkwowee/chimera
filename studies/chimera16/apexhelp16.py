"""Early clean kill versus a two-second firearm trade after first contact.

Regular preplant development pauses and reciprocal first personal gun
damage by +3 seconds, as in prismmatch16. A qualifying directed kill
requires the opening partners to be the opposing gun killer and victim,
a kill 64..320 ticks after forecast, and the killer to survive that tick.
Clean means surviving 128 ticks after that kill or to the round end,
whichever is earlier. A trade instead requires a distinct living teammate
of the victim to kill the killer with a firearm in those 128 ticks. Both
shooters must survive their kill tick. Other causes or ambiguous deaths
count as neither. Actual first encounters, kill times, and deaths never
enter inference. Simultaneous first encounters use prismmatch's ordering.

A strict trade needs a full second before the first kill. Reply relaxes
this to one second before the trade-back, so an early kill can count.
Trade labels require opposing firearm kills. At prediction,
start with the strict latticekill ordered probability of credited kills.
Fit a gate for the share meeting our timing and endpoint criteria. Fit
separate conditional four-helper-plus-none laws for eligible kills and
remaining credits, integrating both at every forecast for reply. Original
uses raw latticekill terminal cells, which do not have these timings.
Terminal uses their conditional risk with our gate. Constant replaces
the gate with a training prevalence. Prior also uses a training prevalence
for responder risk. All folds exclude both teams, tournament and map.

Distance, aim, wrong-helper and forward/reverse models use braidcover16
features. Angle adds separation, co-exposure and staggered lines against
the same target path. Swap cycles this block among live helpers. All
these are replay opportunities and do not identify intention.
Advance Brier sums over directed pairs per pause. Conditional accuracy
uses realized subsets only as a diagnostic. Positive gain is lower loss.
Paired intervals keep fits fixed. Before_contact and before_kill count
correct alarms at least one second before the respective event.
Common_clock first selects one sufficiently likely timely kill per round
and partitions the calls by predicted conditional trade risk. None
means zero, low below 5%, medium 5% to below 25%, high 25% or more.
Given_correct is a retrospective rate only among realized eligible
kills. Precision uses all alarms in that band.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from braidcover16 import design, norm
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from latticehelp16 import BACK, EDGE, HELP, gather
from latticekill16 import balance, cache, parts, targets
from scipy.special import expit, softmax
from triggerrank16 import fit
from volleyfirst16 import folds


def labels(d, t):
    # The 5s death archive is too short for late trades. Reconstruct
    # all causes out to +448 ticks from the same event log.
    r = t["r"]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    log = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    death = np.full((len(d), 10), 999, int)
    actor = np.full_like(death, -1)
    gun = np.zeros_like(death, bool)
    for (s, m), idx in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{m}.npz")["rounds"]
        for rnd, part in d.iloc[idx].groupby("round").indices.items():
            u = idx[part]
            a, b = np.searchsorted(log[:, 0], [u.min(), u.min() + 1])
            events = log[a:b]
            start, end = bounds[rnd - 1]
            assert (events[:, 1] <= end).all()
            dt = events[:, 1] - (start + 64 * d.seconds.to_numpy()[u, None])
            rows, cols = np.where((dt > 0) & (dt <= 448))
            v = u[rows]
            j = events[cols, 3]
            death[v, j] = dt[rows, cols]
            actor[v, j] = events[cols, 2]
            gun[v, j] = events[cols, 4] > 0
    death, actor, gun = death[r], actor[r], gun[r]
    np.testing.assert_array_equal(death.clip(max=321), t["dead"])
    use = death <= 320
    np.testing.assert_array_equal(actor[use], t["who"][use])
    at = np.arange(len(r))[:, None]
    pair = t["y"][:, EDGE]
    start = t["lead"][:, EDGE]
    credit = pair & (t["who"][:, J] == I)
    kill = death[:, J]
    back = death[:, I]
    other = actor[:, I]
    assert np.all(kill[credit] >= start[credit])
    valid = credit & gun[:, J] & (back > kill)
    early = valid & (kill >= 64)
    safe = back > kill + 128
    response = (
        (back <= kill + 128)
        & (other >= 0)
        & (other != J)
        & (other // 5 == J // 5)
        & gun[:, I]
        & (death[at, other] > back)
    )
    traded = early & response
    clean = early & safe
    assert not (clean & traded).any()
    print(
        "credits,gun,late,clean,trades,extended",
        credit.sum(),
        valid.sum(),
        early.sum(),
        clean.sum(),
        traded.sum(),
        (traded & (back > 320)).sum(),
        flush=True,
    )
    fast = valid & (kill < 64) & response & (back >= 64)
    print("early kill then timed trade", fast.sum())
    return dict(
        reply=traded | fast,
        fast=fast,
        credit=credit,
        valid=valid,
        eligible=clean | traded,
        trade=traded,
        clean=clean,
        other=other,
        pair=pair,
        kill=kill,
        back=back,
        start=start,
        instant=valid & (kill < 64),
        ordinary=valid & response,
    )


def forecasts(r):
    with np.load(balance("strict")) as z:
        np.testing.assert_array_equal(z["r"], r)
        p = z["prob"]
        w = z["who"][:, :, None]
    with np.load(cache("strict")) as f:
        np.testing.assert_array_equal(f["r"], r)
        h = f["ordered"]
        ordered = w * h[:, 0] + (1 - w) * h[:, 1]

    # Flatten the 25 unordered cells into 50 orientations.
    def unroll(a):
        return a[:, EDGE, (I >= 5).astype(int)]

    incidence = unroll(parts(ordered) * p[:, :, None])
    clean = unroll(ordered[:, :, [1, 3]] * p[:, :, None])
    cross = unroll(ordered[:, :, [7, 5]] * p[:, :, None])
    assert np.all(clean + cross <= incidence + 1e-7)
    return incidence, clean, cross


def gate(g, row, e):
    x = g["state"][row, e]
    shots = g["cue"][row, e]
    line = g["forward"][row, e]
    reverse = g["reverse"][row, e]
    a, b = x[:, 2], x[:, 3]
    both = x[:, 9] * x[:, 10]
    either = np.maximum(x[:, 9], x[:, 10])
    clear = x[:, 13] * (1 - x[:, 15])
    hp = x[:, 19]
    path = g["open"][row, e].mean(2)
    near = x[:, 0]
    return np.column_stack(
        [
            x[:, [0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]],
            both,
            either,
            a**4,
            b**4,
            clear * a,
            clear * b,
            clear * a**4,
            clear * b**4,
            near * both,
            near * either,
            x[:, 9] * a,
            x[:, 10] * b,
            x[:, 9] * b,
            x[:, 10] * a,
            near * a,
            near * b,
            either * hp,
            a * hp,
            x[:, 9] * x[:, 16],
            x[:, 10] * x[:, 17],
            shots[:, :10],
            shots[:, 2] * a,
            shots[:, 3] * b,
            shots[:, 2] * clear,
            shots[:, 3] * clear,
            line[:, 0],
            line[:, 1],
            reverse[:, 0],
            path,
            path[:, 0] * a,
            path[:, 0] * b,
            path[:, 0] * near,
            near * x[:, 23],
            near * x[:, 22],
        ]
    ).astype("f")


def actors(g, row, e):
    r = row[:, None]
    i, j = I[e, None], J[e, None]
    helper = HELP[e]
    valid, mat = design(g, row, e)
    line = 5 * helper + i % 5
    who = g["state"][r, line]
    victim = g["pose"][r, j] - g["pose"][r, i]
    ally = g["pose"][r, helper] - g["pose"][r, i]

    def width(a, b):
        return 1 - (a * b).sum(2) / (norm(a) * norm(b)).clip(min=1)

    gap = width(victim, ally)
    path = g["open"][r, line]
    primary = g["open"][r, BACK[e, None]]
    forward = width(victim + g["move"][r, j] - g["move"][r, i], ally + g["move"][r, helper] - g["move"][r, i])
    clear = path.mean((2, 3))
    same = (path * primary).mean((2, 3))
    later = (primary[:, :, :2] * path[:, :, 1:]).mean((2, 3))

    def pack(*values):
        return np.pad(np.stack(values, axis=-1), ((0, 0), (0, 1), (0, 0))).astype("f")

    add = pack(
        gap,
        forward,
        gap * who[:, :, 2],
        gap * who[:, :, 9],
        clear,
        same,
        later,
        forward * clear,
        forward * same,
        forward * later,
        forward * who[:, :, 2],
    )
    perm = np.broadcast_to(np.arange(4), helper.shape)
    for lag in (3, 2, 1):
        alt = (np.arange(4) + lag) % 4
        perm = np.where(valid[:, alt], alt, perm)
    cycle = np.column_stack([perm, np.full(len(row), 4)])
    shifted = add[np.arange(len(row))[:, None], cycle]
    motion = mat["motion"]
    return valid, dict(
        distance=mat["distance"],
        aim=mat["angle"],
        wrong=mat["wrong"],
        motion=motion,
        reverse=mat["reverse"],
        angle=np.concatenate([motion, add], axis=2),
        swap=np.concatenate([motion, shifted], axis=2),
    )


def estimate(d, t, g, z):
    from commitjoint16 import fitlog

    r = t["r"]
    n = len(r)
    _, groups = folds(d, r, len(load_forecasts()[0]), "strict")
    # Retain all credited kills when training the lead-time model.
    u, v = np.where(z["credit"])
    x = gate(g, u, v).astype(float)
    y = z["eligible"][u, v]
    timing = np.full((n, x.shape[1] + 1), np.nan)
    base = np.zeros((n, 3))
    for a, b in groups:
        sel = a[u]
        model = fitlog(x[sel], y[sel], 0.35)
        timing[b] = np.r_[model.coef_[0], model.intercept_]
        base[b, 0] = y[sel].mean()
        base[b, 1] = z["trade"][a].sum() / z["eligible"][a].sum()
        base[b, 2] = z["fast"][a].sum() / ((z["credit"] & ~z["eligible"])[a].sum())
    assert np.isfinite(timing).all()
    row, e = np.where(z["credit"])
    valid, mat = actors(g, row, e)
    target = np.column_stack([(HELP[e] == z["other"][row, e, None]) & z["reply"][row, e, None], ~z["reply"][row, e]])
    timed = z["eligible"][row, e]
    assert not (target & ~valid).any() and (target.sum(1) == 1).all()

    def train(args):
        key, late = args
        group = timed == late
        x = mat[key]
        coef = np.full((n, x.shape[2]), np.nan)
        for a, b in groups:
            sel = a[row] & group
            # Concentrate the less frequent late-trade coefficients
            # around zero (lambda 18 as in the trigger-time ranker).
            coef[b] = fit(x[sel], valid[sel], target[sel], prior=np.zeros(x.shape[2]))
        assert np.isfinite(coef).all()
        post = softmax(np.where(valid, np.einsum("ijk,ik->ij", x, coef[row]), -np.inf), axis=1)
        acc = target[np.arange(len(e)), np.argmax(post[:, :4], axis=1)][group].sum()
        print(key, late, acc, ((post[group] - target[group]) ** 2).sum(1).mean(), flush=True)
        return args, coef

    with ThreadPoolExecutor(max_workers=4) as pool:
        coef = dict(pool.map(train, [(key, late) for late in (True, False) for key in mat]))
    return timing, base, coef


def score(t, g, timing, base, coef):
    incidence, plain, cross = forecasts(t["r"])
    row, e = np.where(incidence > 0)
    byclock = np.zeros_like(incidence)
    inferred = {key: np.zeros((*incidence.shape, 4), dtype="f") for key in coef}
    for start in range(0, len(row), 10000):
        u = row[start : start + 10000]
        v = e[start : start + 10000]
        x = gate(g, u, v)
        byclock[u, v] = expit(np.einsum("ij,ij->i", x, timing[u, :-1]) + timing[u, -1])
        valid, mat = actors(g, u, v)
        for name, beta in coef.items():
            scores = np.einsum("ijk,ik->ij", mat[name[0]], beta[u])
            inferred[name][u, v] = softmax(np.where(valid, scores, -np.inf), axis=1)[:, :4]
    mass = byclock * incidence
    # The prior terminal proxy counts deaths elsewhere by +5;
    # it is a reference rather than the actual trade endpoint.
    terminal = cross / (plain + cross).clip(min=1e-15)
    probs = {k: q.sum(2) for (k, late), q in inferred.items() if late}
    fast = {k: q.sum(2) for (k, late), q in inferred.items() if not late}
    probs.update(terminal=terminal, prior=np.broadcast_to(base[:, 1, None], incidence.shape))
    fast.update(terminal=terminal, prior=np.broadcast_to(base[:, 2, None], incidence.shape))
    result = {
        k: dict(clean=mass * (1 - p), trade=mass * p, reply=mass * p + (incidence - mass) * fast[k])
        for k, p in probs.items()
    }
    for key in probs:
        result[key]["any"] = mass
    result["constant"] = dict(
        clean=incidence * base[:, 0, None] * (1 - probs["motion"]),
        trade=incidence * base[:, 0, None] * probs["motion"],
        any=incidence * base[:, 0, None],
    )
    result["constant"]["reply"] = result["constant"]["trade"] + incidence * (1 - base[:, 0, None]) * fast["motion"]
    result["original"] = dict(clean=plain, trade=cross, any=plain + cross, reply=cross)
    return result, probs, inferred, byclock


def intervals(d, t, z, pred, probs, inferred):
    frame = d.iloc[t["r"]].reset_index(drop=True)
    out = []

    def add(section, metric, fr, a, b, ref, key, events):
        diff = a - b
        out.append(
            dict(
                section=section,
                metric=metric,
                model=key,
                reference=ref,
                n=len(fr),
                hits=events,
                baseline=a.mean(),
                score=b.mean(),
                gain=diff.mean(),
                **compare(fr, diff, np.full(len(fr), 1 / len(fr))),
            )
        )

    tests = [
        ("distance", "motion"),
        ("aim", "motion"),
        ("reverse", "motion"),
        ("motion", "angle"),
        ("swap", "angle"),
        ("wrong", "aim"),
        ("prior", "angle"),
        ("terminal", "angle"),
    ]
    for metric in ("clean", "trade", "reply"):
        y = z[metric]
        errors = {k: ((v[metric] - y) ** 2).sum(1) for k, v in pred.items()}
        for ref, key in tests + [("original", "angle"), ("constant", "motion")]:
            add("advance", metric, frame, errors[ref], errors[key], ref, key, y.sum())
        if metric == "clean":
            continue
        sel = z["eligible"] if metric == "trade" else z["credit"] & ~z["eligible"]
        row, e = np.where(sel)
        target = y[row, e]
        entity = (HELP[e] == z["other"][row, e, None]) & target[:, None]
        for task in ("trade_risk", "named_helper", "top_error"):
            values = {}
            for (name, late), v in inferred.items():
                if late != (metric == "trade"):
                    continue
                p = v[row, e].astype(float)
                if task == "trade_risk":
                    values[name] = (p.sum(1) - target) ** 2
                elif task == "named_helper":
                    values[name] = (p.sum(1) - target) ** 2 + ((p - entity) ** 2).sum(1)
                else:
                    values[name] = 1 - entity[np.arange(len(row)), p.argmax(1)][target].astype(int)
            if task == "trade_risk" and metric == "trade":
                for name in ("prior", "terminal"):
                    values[name] = (probs[name][row, e] - target) ** 2
            for ref, key in tests:
                if ref not in values:
                    continue
                a = row[target] if task == "top_error" else row
                add(
                    "given_eligible" if metric == "trade" else "given_remaining_credit",
                    task,
                    frame.iloc[a],
                    values[ref],
                    values[key],
                    ref,
                    key,
                    target.sum(),
                )
    return out


def calls(d, t, z, pred, inferred):
    fr = d.iloc[t["r"]].reset_index(drop=True)
    rounds = fr.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    seconds = fr.seconds.to_numpy()
    n = len(fr)
    rows = []
    root = np.arange(n)
    levels = dict(clean=(0.1, 0.15, 0.2, 0.25), trade=(0.02, 0.05, 0.1), reply=(0.05, 0.10, 0.15))
    # All thresholds select the highest probability pair at the first
    # qualifying clock each round. No suppression using observed kills.
    for key in ("original", "terminal", "distance", "motion", "angle", "swap"):
        for metric, cuts in levels.items():
            v = pred[key][metric]
            e = v.argmax(1)
            peak = v[root, e]
            y = z[metric]
            for cutoff in cuts:
                u = np.flatnonzero(peak >= cutoff)
                u = u[np.lexsort((seconds[u], rounds[u]))]
                a = u[np.unique(rounds[u], return_index=True)[1]]
                if not len(a):
                    continue
                hit = y[a, e[a]]
                good = a[hit]
                start = z["start"][good, e[good]]
                kill = z["kill"][good, e[good]]
                end = z["back"][good, e[good]]
                lead = end if metric == "reply" else kill
                assert (lead >= 64).all()
                wrong = a[~hit]
                credit = z["credit"][wrong, e[wrong]]
                opening = z["pair"][wrong, e[wrong]]
                quick = z["instant"][wrong, e[wrong]]
                count = len(good)
                rows.append(
                    dict(
                        section="first",
                        metric=metric,
                        model=key,
                        threshold=cutoff,
                        n=len(a),
                        rounds=np.unique(rounds).size,
                        event_rounds=np.unique(rounds[y.any(1)]).size,
                        hits=count,
                        expected=peak[a].sum(),
                        precision=hit.mean(),
                        false_calls=len(wrong),
                        false_pair=(~opening).sum(),
                        false_no_kill=(opening & ~credit).sum(),
                        false_fast=quick.sum(),
                        false_other=(credit & ~quick).sum(),
                        before_contact=(start >= 64).sum(),
                        before_kill=(kill >= 64).sum(),
                        lead_median=np.median(lead) / 64 if count else np.nan,
                    )
                )
                if key == "angle" and cutoff == cuts[1] and count:
                    candidates = good[start >= 64]
                    if len(candidates):
                        chosen = candidates[peak[candidates].argmax()]
                        code = e[chosen]
                        print(
                            metric,
                            "example",
                            fr.iloc[chosen][["series", "demo", "round", "seconds"]].tolist(),
                            I[code],
                            J[code],
                            z["other"][chosen, code],
                            peak[chosen],
                            z["start"][chosen, code],
                            z["kill"][chosen, code],
                            z["back"][chosen, code],
                            flush=True,
                        )
    # Name a particular responder as well; derive a lawful probability
    # before selecting the ordered triple and the alarm clock.
    for name in ("distance", "motion", "angle"):
        mass = pred[name]["any"]
        p = mass[:, :, None] * inferred[name, True]
        code = p.reshape(n, -1).argmax(1)
        e = code // 4
        helper = HELP[e, code % 4]
        peak = p[root, e, code % 4]
        for cutoff in (0.01, 0.025, 0.05):
            u = np.flatnonzero(peak >= cutoff)
            u = u[np.lexsort((seconds[u], rounds[u]))]
            a = u[np.unique(rounds[u], return_index=True)[1]]
            traded = z["trade"][a, e[a]]
            hit = traded & (z["other"][a, e[a]] == helper[a])
            good = a[hit]
            rows.append(
                dict(
                    section="first",
                    metric="triple",
                    model=name,
                    threshold=cutoff,
                    n=len(a),
                    rounds=np.unique(rounds).size,
                    event_rounds=np.unique(rounds[z["trade"].any(1)]).size,
                    hits=hit.sum(),
                    expected=peak[a].sum(),
                    precision=hit.mean(),
                    false_calls=(~hit).sum(),
                    incorrect_helper=(traded & ~hit).sum(),
                    before_contact=(z["start"][good, e[good]] >= 64).sum(),
                    before_kill=hit.sum(),
                    lead_median=np.median(z["kill"][good, e[good]]) / 64 if len(good) else np.nan,
                )
            )
    return rows


def warnings(d, t, z, pred, probs):
    # Trigger on the likelihood of EITHER type of timely kill, then
    # assess trade exposure on identical opportunities for every model.
    frame = d.iloc[t["r"]].reset_index(drop=True)
    times = frame.seconds.to_numpy()
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    mass = pred["angle"]["any"]
    score = mass.max(1)
    e = mass.argmax(1)
    eligible = z["eligible"]
    rows = []
    for cutoff in (0.10, 0.15, 0.20):
        u = np.flatnonzero(score >= cutoff)
        u = u[np.lexsort((times[u], rd[u]))]
        chosen = u[np.unique(rd[u], return_index=True)[1]]
        for key in ("distance", "motion", "angle", "swap", "terminal"):
            q = probs[key][chosen, e[chosen]]
            for band, sel in dict(
                none=q == 0, low=(q > 0) & (q < 0.05), medium=(q >= 0.05) & (q < 0.25), high=q >= 0.25
            ).items():
                a = chosen[sel]
                if not len(a):
                    continue
                y = eligible[a, e[a]]
                t0 = z["start"][a, e[a]]
                traded = z["trade"][a, e[a]]
                timely = traded & (t0 >= 64)
                clean = z["clean"][a, e[a]]
                rows.append(
                    dict(
                        section="common_clock",
                        model=key,
                        metric=band,
                        n=len(a),
                        threshold=cutoff,
                        hits=traded.sum(),
                        expected=pred[key]["trade"][a, e[a]].sum(),
                        eligible_kills=y.sum(),
                        clean_kills=clean.sum(),
                        false_fast=z["instant"][a, e[a]].sum(),
                        precision=traded.mean(),
                        given_correct=traded[y].mean() if y.any() else np.nan,
                        forecast_given_correct=q[sel][y].mean() if y.any() else np.nan,
                        before_contact=timely.sum(),
                        before_kill=traded.sum(),
                    )
                )
    return rows


def main():
    d, h = development()[:2]
    t = targets()
    z = labels(d, t)
    g = gather(h, t)
    timing, base, coef = estimate(d, t, g, z)
    pred, probs, inferred, byclock = score(t, g, timing, base, coef)
    records = intervals(d, t, z, pred, probs, inferred) + calls(d, t, z, pred, inferred)
    records += warnings(d, t, z, pred, probs)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "apexhelp.csv", index=False, float_format="%.10g")
    print(
        df.query('section=="advance" and model=="angle"')[
            ["metric", "reference", "baseline", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    print(
        df.query('section=="first" and model=="angle"')[
            ["metric", "threshold", "n", "hits", "expected", "before_contact", "before_kill"]
        ].to_string(index=False)
    )
    np.savez(
        OUT / "apexhelp-local.npz",
        r=t["r"],
        gate=byclock,
        **pred["angle"],
        conditional=inferred["angle", True],
        late_response=inferred["angle", False],
    )


if __name__ == "__main__":
    main()
