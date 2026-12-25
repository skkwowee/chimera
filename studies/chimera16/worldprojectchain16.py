"""Projected openings at either stage of a two-kill race. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldmany16 import race
from worldproject16 import project
from worldrotategate16 import main as run


def reply_features(now, u, s, v, i, j, reply, aim, ready, rays):
    # Among legal replies to each hypothetical first kill, rotate remaining shooters.
    take = np.flatnonzero(reply)
    left = i[take]
    right = j[take]
    order = np.lexsort((s[right], left))
    sorted_left = left[order]
    _, start, size = np.unique(sorted_left, return_index=True, return_counts=True)
    nxt = np.arange(len(order)) + 1
    nxt[start + size - 1] = start
    other = np.empty_like(right)
    other[order] = right[order[nxt]]
    assert (v[other] == s[left]).all() and (s[other] != v[left]).all()
    assert ((s[other] != s[right]) == (np.bincount(left)[left] > 1)).all()

    def features(edge):
        gap = now[u[edge], s[edge], :3] - now[u[edge], v[left], :3]
        close = np.exp(-np.linalg.norm(gap, axis=1) / 500)
        return np.c_[close, aim[edge], ready[edge] * rays[edge, 0], ready[edge] * rays[edge, 1] * aim[edge]]

    return take, features(right), features(other)


def separate(u, i, j, take, own, first, second, x, w, fold, clock, respond, swap):
    # Model reply occurrence separately from who answers. Non-replies retain
    # their odds relative to stopping, including at edges with no teammate.
    left = i[take]
    size = np.bincount(left, minlength=len(u))
    eligible = np.flatnonzero(first & (size > 0))
    target = np.bincount(left, second[j[take]], minlength=len(u))
    assert (target[eligible] <= 1).all()
    best = np.zeros((len(u), own.shape[1]))
    np.maximum.at(best, left, own)
    strength = np.zeros_like(best)
    np.add.at(strength, left, own)
    z = np.c_[np.ones(len(u)), size, best, strength]
    other = np.bincount(i, clock, minlength=len(u)) - np.bincount(left, clock[take], minlength=len(u))

    def gate(features):
        b = fit(features[eligible], target[eligible], np.arange(len(eligible)), w[:, u[eligible]], True, pen=32)
        return np.exp((features * b[fold[u]]).sum(1)) * (1 + other)

    def total(rate):
        return np.bincount(left, rate[take], minlength=len(u))

    def replace(amount, source):
        result = clock.copy()
        result[take] = amount[left] * source[take] / total(source)[left]
        np.testing.assert_allclose(total(result)[left], amount[left])
        return result

    yield "identity", replace(total(clock), respond)
    yield "wrong_identity", replace(total(clock), swap)
    yield "equal", replace(total(clock), np.ones_like(clock))
    yield "carry", replace(total(respond), clock)
    yield "simple", replace(gate(z), respond)
    yield "gate", replace(gate(np.c_[z, x]), respond)


def main():
    rows = []
    alerts = []
    warnings = []
    choices = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        # Reuse current pose in the optional future diagnostic slot. No future poses read.
        rays = project(d, r, old, now, now, u, s, v)
        np.testing.assert_array_equal(rays[:, 0], wall[:, 2])
        designs = {}
        for name, k in [("forward", 1), ("peer", 3)]:
            z = rays[:, k]
            local = np.c_[z, z & ~wall[:, 2], z * ready * aim]
            designs[name] = np.c_[edge, local, local[rev]]
        train = first[i]
        h, grp = np.unique(i[train], return_inverse=True)

        def total(z):
            return np.bincount(u, z, minlength=n)

        attack = v == opener[u]
        trade = total((dt <= 128) & attack)
        lead = total(dt * (dt <= 128) * attack)
        two = total(second)
        reply = s[i] == v[j]
        take, own, swapped = reply_features(now, u, s, v, i, j, reply, aim, ready, rays)

        def mass(z):
            return np.bincount(u[i], z, minlength=n)

        traded = mass(first[i] & second[j] & reply)

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            losses = {}
            values = {}
            actor = {}
            choice = {}
            observed = first[i[take]]
            eligible = take[observed]
            unit = u[i[eligible]]
            count = np.bincount(unit, minlength=n)
            selected = use & (count > 1) & (traded > 0)
            assert (total(first)[selected] == 1).all()
            # The direct fit sees only the fixed site state and the current context.
            direct = forecast(extra[:, :, 3:8])
            values["direct"] = ((direct - y) ** 2)[:, None]

            def evaluate(name, a, b):
                stop = a / (1 + np.bincount(i, b, minlength=len(a)))
                joint = stop[i] * b
                e = joint[take] - (first[i[take]] & second[j[take]])
                who = np.bincount(10 * u[i[take]] + s[j[take]], e, minlength=10 * n).reshape(n, 10)
                actor[name] = np.c_[(who**2).sum(1) + who.sum(1) ** 2, (who**2).sum(1)]
                # Diagnostic only. Given the observed first kill and that it was answered,
                # score the identity of the replier among at least two legal candidates.
                if name in ("respond", "swap", "clock", "forward", "constant", "invert", "base"):
                    weight = joint[eligible]
                    share = weight / np.bincount(unit, weight, minlength=n)[unit]
                    truth = second[j[eligible]]
                    peak = np.zeros(n)
                    np.maximum.at(peak, unit, share)
                    actual = np.bincount(unit, share * truth, minlength=n)
                    choice[name] = np.bincount(unit, (share - truth) ** 2, minlength=n)[:, None]
                    choice["uniform"] = (1 - 1 / count.clip(min=1))[:, None]
                    choices.append(
                        dict(
                            split=split,
                            model=name,
                            answers=int((use & (traded > 0)).sum()),
                            multiple=selected.sum(),
                            candidates=count[selected].sum(),
                            hits=(actual[selected] == peak[selected]).sum(),
                            expected=peak[selected].sum(),
                            chance=(1 / count[selected]).sum(),
                            tied=(np.bincount(unit, share == peak[unit], minlength=n)[selected] > 1).sum(),
                        )
                    )
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(a)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                if name == "base":
                    np.testing.assert_allclose(q, prob)
                win = forecast(extra, prob=q)
                if name == "base":
                    np.testing.assert_allclose(win, winner)
                values[name] = ((win - y) ** 2)[:, None]
                est = (by_path * q[:, :, None]).sum(1)
                deaths = q @ sets
                risk = deaths[np.arange(n), opener]
                np.testing.assert_allclose(risk, total(a * attack) + mass(joint * attack[j]), atol=1e-9)
                err = est - goal
                second_pred = np.bincount(j, joint, minlength=len(u))
                losses[name] = np.c_[
                    total((a - first) ** 2) + total(a - first) ** 2,
                    total((second_pred - second) ** 2) + total(second_pred - second) ** 2,
                    (mass(joint) - two) ** 2,
                    (mass(joint * reply) - traded) ** 2,
                    (risk - trade) ** 2,
                    ((deaths - sets[target]) ** 2).sum(1),
                    (win - y) ** 2,
                    (err**2).sum(1) + err.sum(1) ** 2,
                    err.sum(1) ** 2,
                ]
                for cutoff in [0.35, 0.5, 0.65]:
                    flag = use & (risk >= cutoff)
                    ok = flag & (trade > 0)
                    alerts.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            events=trade[use].sum(),
                            calls=flag.sum(),
                            expected=risk[flag].sum(),
                            hits=ok.sum(),
                            errors=(flag & ~ok).sum(),
                            median_s=np.median(lead[ok] - 16) / 64,
                            half_s=(ok & (lead >= 48)).sum(),
                        )
                    )
                print(split, name, flush=True)

            evaluate("base", p, rate)
            evaluate("one", p, np.zeros_like(rate))
            for key, x in designs.items():
                a = race(x, first, u, w, fold)
                coef = np.vstack(
                    [
                        fit(x[j[train]], second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32)
                        for l in range(0, len(w), 6)
                    ]
                )
                b = np.exp((x * coef[fold[u]]).sum(1))[j]
                if key == "forward":
                    evaluate("one_forward", a, np.zeros_like(rate))
                    evaluate("first", a, rate)
                    # Is the next shooter the same, avenging a teammate, or on the same side?
                    roles = np.c_[s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5]
                    z = np.c_[x[j[train]], roles[train]]
                    co = np.vstack(
                        [fit(z, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
                    )
                    raw = (x * co[fold[u], :-3]).sum(1)[j]
                    for k in range(3):
                        raw += roles[:, k] * co[fold[u[i]], k - 3]
                    evaluate("role", a, np.exp(raw))
                    evaluate("second", p, b)
                    # Learn duration conditional on the first edge, then integrate over its two bins.
                    early = dt <= 48
                    obs = np.flatnonzero(first)
                    wf = w[:, u[obs]]
                    co1 = fit(x[obs], early[obs], np.arange(len(obs)), wf, True, pen=32)
                    short = expit((x * co1[fold[u]]).sum(1))
                    prior = (wf @ early[obs]) / wf.sum(1)
                    clocks = {"clock": short, "prior": prior[fold[u]], "reversed": 1 - short}
                    clock_scores = {k: total(first * (v0 - early) ** 2)[:, None] for k, v0 in clocks.items()}
                    compare(
                        rows,
                        meta,
                        g,
                        use & (total(first) > 0),
                        16,
                        "observed_first",
                        split,
                        clock_scores,
                        [("clock", "prior"), ("clock", "reversed")],
                        ["early"],
                    )
                    # Unconditional early event, with and without identifying the pair.
                    timed = {}
                    for name, pr in {**clocks, "direct": None}.items():
                        q = race(x, first & early, u, w, fold) if pr is None else a * pr
                        target_early = first & early
                        actual = total(target_early)
                        risk = total(q)
                        timed[name] = np.c_[(risk - actual) ** 2, total((q - target_early) ** 2) + (risk - actual) ** 2]
                        for cutoff in [0.35, 0.5, 0.65]:
                            flag = use & (risk >= cutoff)
                            ok = flag & (actual > 0)
                            lead_time = total(dt * target_early) - 16
                            warnings.append(
                                dict(
                                    split=split,
                                    model=name,
                                    threshold=cutoff,
                                    reads=use.sum(),
                                    events=actual[use].sum(),
                                    calls=flag.sum(),
                                    expected=risk[flag].sum(),
                                    hits=ok.sum(),
                                    errors=(flag & ~ok).sum(),
                                    median_s=np.median(lead_time[ok]) / 64 if ok.any() else np.nan,
                                    quarter_s=(ok & (lead_time >= 16)).sum(),
                                )
                            )
                    compare(
                        rows,
                        meta,
                        g,
                        use,
                        16,
                        "forecast",
                        split,
                        timed,
                        [("clock", "prior"), ("clock", "reversed"), ("clock", "direct")],
                        ["early", "early_pair"],
                    )
                    # Center the early indicator so regularization is symmetric.
                    z = np.c_[x[j[train]], early[i[train]] * 2.0 - 1.0]
                    co2 = np.vstack(
                        [fit(z, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
                    )
                    raw2 = (x * co2[fold[u], :-1]).sum(1)[j]
                    delta = co2[fold[u[i]], -1]
                    rates = [np.exp(raw2 + delta), np.exp(raw2 - delta)]
                    scale = [1 / (1 + np.bincount(i, rr, minlength=len(a))) for rr in rates]
                    for name, pr in clocks.items():
                        stop0 = pr * scale[0]
                        stop1 = (1 - pr) * scale[1]
                        # Convert the mixture back to continuation odds relative to stopping.
                        mix = (stop0[i] * rates[0] + stop1[i] * rates[1]) / (stop0 + stop1)[i]
                        np.testing.assert_allclose(1 / (1 + np.bincount(i, mix, minlength=len(a))), stop0 + stop1)
                        evaluate(name, a, mix)
                        if name == "clock":
                            clock = mix
                    # Allow the clock to change which teammate can answer the first kill.
                    rates_by_actor = {}
                    for variant, loc in [("respond", own), ("swap", swapped)]:
                        block = np.zeros((len(j), loc.shape[1]), dtype=np.float32)
                        block[take] = loc
                        design = np.c_[roles, block]
                        effects = np.c_[np.ones(len(j)), reply, block]
                        z = np.c_[x[j[train]], design[train], effects[train] * (2.0 * early[i[train], None] - 1.0)]
                        co3 = np.vstack(
                            [
                                fit(z, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32)
                                for l in range(0, len(w), 6)
                            ]
                        )
                        cut = x.shape[1]
                        raw3 = (x * co3[fold[u], :cut]).sum(1)[j]
                        for k in range(design.shape[1]):
                            raw3 += design[:, k] * co3[fold[u[i]], cut + k]
                        shift = np.zeros_like(raw3)
                        for k in range(effects.shape[1]):
                            shift += effects[:, k] * co3[fold[u[i]], cut + design.shape[1] + k]
                        odds = [np.exp(raw3 + shift), np.exp(raw3 - shift)]
                        scales = [1 / (1 + np.bincount(i, rr, minlength=len(a))) for rr in odds]
                        for label, pr in [(variant, short)] + (
                            [("invert", 1 - short), ("constant", prior[fold[u]])] if variant == "respond" else []
                        ):
                            left = pr * scales[0]
                            right = (1 - pr) * scales[1]
                            rates_by_actor[label] = (left[i] * odds[0] + right[i] * odds[1]) / (left + right)[i]
                            evaluate(label, a, rates_by_actor[label])
                    for label, odds in separate(
                        u,
                        i,
                        j,
                        take,
                        own,
                        first,
                        second,
                        x,
                        w,
                        fold,
                        clock,
                        rates_by_actor["respond"],
                        rates_by_actor["swap"],
                    ):
                        evaluate(label, a, odds)
                    for label in ("identity", "wrong_identity", "equal"):
                        # Changing only the replier cannot change the two victims.
                        np.testing.assert_allclose(losses[label][:, 2:], losses["clock"][:, 2:], atol=1e-10)
                evaluate(key, a, b)
            tests = [("forward", k) for k in ["base", "peer", "first", "second"]] + [
                ("first", "base"),
                ("second", "base"),
                ("base", "one"),
                ("forward", "one_forward"),
                ("role", "forward"),
                ("role", "base"),
            ]
            tests.extend([("clock", k) for k in ["forward", "prior", "reversed", "base"]])
            contrasts = [("respond", k) for k in ["swap", "invert", "constant", "clock", "role", "forward"]]
            contrasts.extend(
                [("identity", k) for k in ["clock", "wrong_identity", "equal", "respond"]]
                + [("gate", k) for k in ["simple", "clock", "identity", "respond"]]
                + [("carry", "clock"), ("simple", "clock")]
            )
            tests.extend(contrasts)
            compare(
                rows,
                meta,
                g,
                selected,
                16,
                "given_reply",
                split,
                choice,
                [("respond", k) for k in ["swap", "clock", "forward", "constant", "invert", "uniform"]]
                + [("base", "uniform")],
                ["who"],
            )
            compare(rows, meta, g, use, 16, "responder", split, actor, contrasts, ["actor_or_none", "actor_components"])
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "heads",
                split,
                values,
                [(k, "direct") for k in ["clock", "base", "forward"]],
                ["win"],
            )
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "all",
                split,
                losses,
                tests,
                ["pair", "second_pair", "two", "reply", "trade", "survival", "win", "plant_site", "plant"],
            )

        return score

    run(chain=chain)
    pd.DataFrame(choices).to_csv(OUT / "worldprojectchain16_choices.csv", index=False, float_format="%.6f")
    pd.DataFrame(warnings).to_csv(OUT / "worldprojectchain16_timing.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldprojectchain16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldprojectchain16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
