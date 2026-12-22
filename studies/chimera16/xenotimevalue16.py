"""Xenotime. Does prior rival gunfire or a step tell us which ally responds?

Fixed primary: strict development summed Brier on Wavellite's 9,578
opportunities. Score the named ally who first hits the selected rival
in ticks 32..128 after a kill, with no earlier opposing firearm HP
to or from that rival. The rival has highest precomputed projected
and current aim toward the killer plus a proximity term. Distinct
tied edges, other exchanges involving the rival, shorter rounds
without a qualifying response and early events count as null. A
later death of the original killer does not censor a response.

Keep Wavellite Factor incidence fixed. Learn softmax assignment on
all observed ally responses (+1..128) in each legal training fold,
and integrate probabilities for all eligible held clocks. Compare
Joint to Matched. Matched adds distance, approach and angular change
interactions without rival sound messages to Wavellite Role. Joint
gates copies of these interactions on a step and/or firearm discharge
recorded for that rival in ticks -32..-17. Compare each in isolation.
At tick -16 freeze both player positions, eye heights and stance
and vary only the candidate ally's view angles through the kill.
Use relative position at -16 for the forward movement component,
1100-unit nominal step range and exp(-distance/650) gun weight.
The aim measure is exp(-3D view error in degrees / 15).
No audio receipt labels, terrain attenuation, or causal interpretation.
A missing message is not proof of quiet. Exact ticks use 64 Hz.
Training scales, coefficients and conditional risk sets never use
held outcomes. No future inputs at inference.

Other comparisons exploratory. Shift uses -48..-33. Concurrent uses
-16..-1, overlapping the measured rotation. Substitute changes the
emitter flag to a different rival where available. No_turn has only
emission-weighted distance and approach. Fixed_angle keeps the
distance-dependent prior orientation through both samples to probe
relative movement instead of turns. Late_learner estimates assignment
from delayed responses only. Original recovers Wavellite Cue using
current distance and unfrozen positions. Given scores attribution
conditional on a realized delayed response with two or more available
allies. Multi_rival requires another living opponent. Step_only and
Gun_only require messages of just the specified kind in -32..-17.
Paired intervals bootstrap series at fixed predictions. Development
panels overlap and do not account for repeated selection.

At a named threshold use the earliest clock per round, highest joint
name probability at tied ticks. Leads in ticks are on correct calls.
Available excludes demos where the sampled player_sound channel
has no recorded events. First retains the first eligible clock per
round. Multi_rival also requires at least two choices of helper.

Specialist reverses the timing factorization. Estimate unique contact,
rival receiving damage, an ally dealing it, and finally a delay given
ally contact. This uses Wavellite Late with Late_learner identities.
Timing applies that same occurrence forecast with Matched identities.
Fixed_call uses the Matched model's top-name threshold crossings,
keeping the same name, tick and round even if another model's top
player differs. Score the binary named result at those fixed clocks.
This is a calibration diagnostic selected on Matched probabilities.

For strict win tests only, estimate a training logistic price of a
delayed ally hit and responder traits centered among available allies.
Use HP, kit or carrier role, proximity, equipment and exposure to or
pressure on other rivals over Access and current duel covariates.
Apply half the expected logit change versus standard incidence with
Matched assignments to held Orchid Chain at active clocks, unchanged
if there are no allies. No held forecast enters training. Equal clock
weights. No inference of deliberate assistance or causal value.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from orchidvalue16 import observed, panel, predictors
from scipy.special import expit, logit
from wavellitevalue16 import (
    OUT,
    assignment_inputs,
    choose,
    design,
    first,
    fit,
    intercept,
    intervals,
    prepare,
    read,
    rotate,
)


def sounds(z, d):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    a, b = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    out = np.zeros((len(a), 10, 3, 2), bool)
    for k in np.flatnonzero(d["eligible"]):
        _, tick, src, _, gun, kind, _ = ev[a[k] : b[k]].T
        age = z["tick"][k] - tick
        keep = (age >= 1) & (age <= 48) & (src >= 0) & ((kind == 3) | ((kind == 2) & (gun > 0)))
        out[k, src[keep], (age[keep] - 1) // 16, kind[keep] - 2] = True
    np.testing.assert_array_equal(out[:, :, 1:].reshape(len(a), 10, 4), d["sound"])
    with np.load(OUT / "demosound-local.npz") as f:
        d["audio"] = f["available"][z["r"]]
        print("missing demo sound", (~d["audio"] & d["eligible"]).sum())
    return out


def inputs(z, d):
    signals = sounds(z, d)
    n = len(z["r"])
    r = np.arange(n)
    rival = d["b"]
    x = z["x"][:, 1]
    old = z["x"][:, 0]
    other = rotate(z["ok"])[r, rival]
    prev = old.copy()
    prev[:, :, 3:5] = x[:, :, 3:5]

    def align(p):
        return np.exp(-degrees(p)[r, :, rival] / 15)

    before = align(old)
    after = align(prev)
    still = x.copy()
    still[:, :, 3:5] = old[:, :, 3:5]
    view = z["geom"][r, 0, :, rival, 3]
    delta = old[r, rival, None, :3] - old[:, :, :3]
    distance = np.linalg.norm(delta, axis=2)
    w = np.stack([np.exp(-distance / 650), distance <= 1100], 2)
    motion = x[:, :, :3] - old[:, :, :3]
    advance = ((motion * delta).sum(2) / distance.clip(1) / 64).clip(-1, 1)
    ally = assignment_inputs(z, d)
    role = ally["role"]

    def links(diff):
        inputs = np.stack([np.ones_like(before), advance, diff, diff * (1 - view)], 2)
        return w[:, :, :, None] * inputs[:, :, None, :]

    frame = links(after - before)
    movement = links(align(still) - before)
    cue = signals[r, rival, 1]
    d.update(cue=cue, other=other, turn=after - before, blocked=view <= 0)

    def cat(*parts):
        return np.concatenate([p.reshape(n, 10, -1) for p in parts], 2).astype("f")

    def expand(flag, block=frame):
        return block * flag[:, None, :, None]

    now = expand(cue)
    base = cat(role, frame)
    samples = dict(
        role=role,
        original=ally["cue"],
        matched=base,
        joint=cat(base, now),
        step=cat(base, now[:, :, 1]),
        gun=cat(base, now[:, :, 0]),
        shift=cat(base, expand(signals[r, rival, 2])),
        concurrent=cat(base, expand(signals[r, rival, 0])),
        substitute=cat(base, expand(signals[r, other, 1])),
        no_turn=cat(base, now[:, :, :, :2]),
        fixed_angle=cat(base, expand(cue, movement)),
        late_learner=cat(base, now),
        late_matched=base,
    )
    return samples


def refit(z, d, feat, s):
    with np.load(OUT / "islegrid-local.npz") as f:
        ii = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(f["r"][ii], z["r"])
        tests = f[s + "_test"][:, ii]
    eligible = d["eligible"]
    ix = np.flatnonzero(eligible & tests.any(0))
    probs = {k: np.zeros((len(ix), 10)) for k in feat}
    opportunity = np.zeros(len(ix))
    late = np.zeros(len(ix))
    marked = np.zeros(len(ix))
    delayed = d["y"] & (d["lead"] >= 32)
    for train, test in zip(z["train"][s], tests, strict=True):
        keep = test[ix]
        if not keep.any():
            continue
        marked[keep] += 1
        v = ix[keep]
        u = eligible & train
        assert not np.intersect1d(z["r"][u], z["r"][v]).size
        a = intercept(design(d["designs"]["cover"], u))
        quiet = d["lead"] >= 32
        survived = expit(a[v] @ fit(a[u], quiet[u].astype(float), 80))
        later = expit(a[v] @ fit(a[u & quiet], delayed[u & quiet].astype(float), 80))
        opportunity[keep] = survived * later
        contact = d["state"] > 0
        scored = (d["state"] == 1) | (d["state"] == 2)
        weight = np.ones(len(v))
        for outcome, w in [(contact, u), (scored, u & contact), (d["y"], u & scored), (quiet, u & d["y"])]:
            weight *= expit(a[v] @ fit(a[w], outcome[w].astype(float), 80))
        late[keep] = weight
        for key, inputs in feat.items():
            fitrows = u & (delayed if key.startswith("late_") else d["y"])
            probs[key][keep] = choose(inputs, d["mates"], fitrows, v, d["who"])
    np.testing.assert_array_equal(marked, 1)
    for a in probs.values():
        np.testing.assert_allclose(a.sum(1), 1)
        assert not a[~d["mates"][ix]].any()
    return ix, opportunity, probs, late


def summarize(z, d, s, ix, opportunity, probs, rows, late):
    evt = d["y"][ix] & (d["lead"][ix] >= 32)
    src = d["who"][ix]
    many = d["mates"][ix].sum(1) >= 2
    other = d["other"][ix] != d["b"][ix]
    gun, step = d["cue"][ix].T
    first_clock = first(z["r"][ix], z["tick"][ix], -ix)
    scopes = dict(
        all=np.ones(len(ix), bool),
        available=d["audio"][ix],
        given=many & evt,
        multi_rival=many & other,
        step_only=step & ~gun,
        gun_only=gun & ~step,
        first=np.isin(np.arange(len(ix)), first_clock),
    )
    checks = [
        ("matched", "joint"),
        ("gun", "joint"),
        ("step", "joint"),
        ("shift", "joint"),
        ("substitute", "joint"),
        ("no_turn", "joint"),
        ("fixed_angle", "joint"),
        ("concurrent", "joint"),
    ]
    for scope, mask in scopes.items():
        if scope == "first" and s != "strict":
            continue
        use = np.flatnonzero(mask)
        a = ix[use]
        law = opportunity[use] if scope != "given" else np.ones(len(use))
        y = evt[use, None] & (src[use, None] == np.arange(10))
        loss = {key: ((p[use] * law[:, None] - y) ** 2).sum(1) + (law - evt[use]) ** 2 for key, p in probs.items()}
        for key, role in [("timing", "matched"), ("specialist", "late_learner")]:
            weight = late[use] if scope != "given" else law
            loss[key] = ((probs[role][use] * weight[:, None] - y) ** 2).sum(1) + (weight - evt[use]) ** 2
        pairs = checks if scope in ("all", "given") else checks[:5]
        if scope == "all":
            pairs = pairs + [
                ("role", "original"),
                ("role", "matched"),
                ("matched", "step"),
                ("matched", "gun"),
                ("late_matched", "late_learner"),
                ("joint", "late_learner"),
                ("matched", "timing"),
                ("timing", "specialist"),
                ("joint", "specialist"),
            ]
        diffs = np.column_stack([loss[k] - loss[q] for k, q in pairs])
        ci = intervals(z["frame"].iloc[a].reset_index(drop=True), np.ones(len(a)) / len(a), diffs)
        if scope == "all" and s == "strict":
            np.testing.assert_allclose(loss["role"].mean(), 0.0973258960, atol=1e-8)
            np.testing.assert_allclose(loss["original"].mean(), 0.0972744505, atol=1e-8)
        for m, (k, q) in enumerate(pairs):

            def count(key, use=use):
                key = {"timing": "matched", "specialist": "late_learner"}.get(key, key)
                return ((probs[key][use].argmax(1) == src[use]) & evt[use]).sum()

            row = dict(
                split=s,
                scope=scope,
                ref=k,
                model=q,
                n=len(a),
                cases=evt[use].sum(),
                base=loss[k].mean(),
                score=loss[q].mean(),
                gain=diffs[:, m].mean(),
                low=ci["series_low"][m],
                high=ci["series_high"][m],
                drop_one=ci["series_omit_min"][m],
                base_top=count(k),
                top=count(q),
            )
            rows.append(row)
            if scope == "all" and (m == 0 or s == "strict"):
                print(s, scope, k, q, *[round(row[c], 8) for c in ["base", "score", "gain", "low", "high"]], flush=True)
    if s != "strict":
        return
    probs["specialist"] = probs["late_learner"]
    for key in ["matched", "joint", "specialist"]:
        probability = probs[key].max(1) * (late if key == "specialist" else opportunity)
        slot = probs[key].argmax(1)
        for threshold in [0.1, 0.2]:
            sel = np.flatnonzero(probability >= threshold)
            j = ix[sel]
            loc = sel[first(z["r"][j], z["tick"][j], probability[sel])]
            hit = evt[loc] & (slot[loc] == src[loc])
            ages = d["lead"][ix[loc]]
            rows.append(
                dict(
                    split=s,
                    scope="call",
                    model=key,
                    n=len(loc),
                    cases=evt[loc].sum(),
                    top=hit.sum(),
                    threshold=threshold,
                    mean=probability[loc].mean(),
                    obs=hit.mean(),
                    lead=np.median(ages[hit]),
                    second=(hit & (ages >= 64)).sum(),
                )
            )
            print(rows[-1])
            if key == "matched":
                a = ix[loc]

                def price(k, w, loc=loc, slot=slot):
                    return w[loc] * probs[k][loc, slot[loc]]

                base = probability[loc]
                risks = {
                    "joint": price("joint", opportunity),
                    "timing": price("matched", late),
                    "specialist": price("specialist", late),
                }
                diff = np.column_stack([(base - hit) ** 2 - (p - hit) ** 2 for p in risks.values()])
                ci = intervals(z["frame"].iloc[a], np.ones(len(a)) / len(a), diff)
                for index, (variant, prediction) in enumerate(risks.items()):
                    rows.append(
                        dict(
                            split=s,
                            scope="fixed_call",
                            n=len(a),
                            threshold=threshold,
                            ref="matched",
                            model=variant,
                            base=((base - hit) ** 2).mean(),
                            score=((prediction - hit) ** 2).mean(),
                            gain=diff[:, index].mean(),
                            low=ci["series_low"][index],
                            high=ci["series_high"][index],
                            mean=prediction.mean(),
                            obs=hit.mean(),
                        )
                    )
            if key == "joint" and threshold == 0.1:
                signal = (gun | step)[loc]
                for result in [True, False]:
                    good = np.flatnonzero(signal & (hit == result))
                    if len(good):
                        gain = (
                            probability[loc[good]]
                            - opportunity[loc[good]] * probs["matched"][loc[good], slot[loc[good]]]
                        )
                        k = loc[good[gain.argmax()]]
                        t = ix[k]
                        print(
                            "case",
                            z["kills"][t],
                            z["frame"]["map"].iat[t],
                            z["frame"]["round"].iat[t],
                            d["b"][t],
                            d["cue"][t],
                            slot[k],
                            src[k],
                            d["state"][t],
                            d["lead"][t],
                            probability[k],
                            gain.max(),
                            d["turn"][t, slot[k]],
                            d["blocked"][t, slot[k]],
                        )


def strategic(z, d, ix, law, late, probs, raw, x, rows):
    """No observed responses or earlier-held forecasts enter training."""
    obs, loss, shot = observed(z)
    all_ix, bank, _ = panel(z, obs, loss, shot, raw, x, "strict")
    pos = np.searchsorted(all_ix, ix)
    np.testing.assert_array_equal(all_ix[pos], ix)
    n = len(z["r"])
    at = np.arange(n)
    win = z["frame"].win.to_numpy(float)
    y = np.where(z["sign"] > 0, win, 1 - win)
    with np.load(OUT / "islegrid-local.npz") as f:
        tests = f["strict_test"][:, np.searchsorted(f["r"], z["r"])]
    event = d["y"] & (d["lead"] >= 32)
    hp = z["x"][:, 1, :, 5] / 100
    focus = d["b"]
    c4 = np.load(OUT / "dahliavalue-items-local.npz")
    np.testing.assert_array_equal(c4["kills"], z["kills"])
    carrier, _, _, kit = c4["fields"].transpose(2, 0, 1)
    c4.close()
    g = z["geom"][:, 1]
    xfire = g[:, :, :, 6]
    away = z["ok"] & (np.arange(10) != focus[:, None])
    risk = (xfire * away[:, :, None]).max(1)
    other = (xfire * away[:, None, :]).max(2)
    features = np.stack(
        [hp, np.where(z["plant"][:, None], kit, carrier), risk, other, z["x"][:, 1, :, 7] / 5000, g[at, :, focus, 0]], 2
    )
    ally = d["mates"][:, :, None]
    center = (features * ally).sum(1, keepdims=True) / ally.sum(1, keepdims=True).clip(1)
    # Value a delay and the assignments as deviations within the living roster.
    phi = np.concatenate([np.ones((n, 10, 1)), features - center], axis=2)
    truth = event[:, None] * phi[at, d["who"].clip(min=0)]
    prices = np.zeros((len(ix), 10))
    for train, test in zip(z["train"]["strict"], tests, strict=True):
        u = train & d["eligible"]
        keep = test[ix]
        if not keep.any():
            continue
        a = intercept(design(np.c_[x, d["designs"]["cover"]], u)[u])
        mu = truth[u].mean(0)
        sd = truth[u].std(0).clip(0.08)
        estimate = fit(np.c_[a, (truth[u] - mu) / sd], y[u], 180)[-len(mu) :]
        prices[keep] = phi[ix[keep]] @ (estimate / sd)
    value = dict(chain=bank["chain"])
    ref = law[:, None] * probs["matched"]
    compare = dict(
        joint=law[:, None] * probs["joint"],
        timing=late[:, None] * probs["matched"],
        specialist=late[:, None] * probs["late_learner"],
    )
    for key, p in compare.items():
        v = value["chain"].copy()
        v[pos] = expit(logit(v[pos]) + 0.5 * z["sign"][ix] * ((p - ref) * prices).sum(1))
        value[key] = v
    first_ids = first(z["r"][all_ix], z["tick"][all_ix], -all_ix)
    for label, group in [("all", np.arange(len(all_ix))), ("first", first_ids)]:
        frame = z["frame"].iloc[all_ix[group]].reset_index(drop=True)
        ci = intervals(
            frame,
            np.ones(len(group)) / len(group),
            np.column_stack(
                [
                    ((value["chain"][group] - win[all_ix[group]]) ** 2 - (value[name][group] - win[all_ix[group]]) ** 2)
                    for name in compare
                ]
            ),
        )
        for m, name in enumerate(compare):
            rec = dict(
                split="strict",
                scope="win_" + label,
                n=len(group),
                model=name,
                ref="chain",
                base=((value["chain"][group] - win[all_ix[group]]) ** 2).mean(),
                score=((value[name][group] - win[all_ix[group]]) ** 2).mean(),
                low=ci["series_low"][m],
                high=ci["series_high"][m],
            )
            rec["gain"] = rec["base"] - rec["score"]
            rows.append(rec)
            print(label, name, round(rec["gain"], 9), flush=True)


def main():
    z = read()
    raw, x = predictors(z)
    d = prepare(z)
    feat = inputs(z, d)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, op, probs, late = refit(z, d, feat, s)
        summarize(z, d, s, ix, op, probs, rows, late)
        if s == "strict":
            strategic(z, d, ix, op, late, probs, raw, x, rows)
    pd.DataFrame(rows).to_csv(OUT / "xenotimevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
