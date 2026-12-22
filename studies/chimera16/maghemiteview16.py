"""Maghemite. Do forecast turns improve forecasts of a later line and shot?

Development-only replay analysis extending Ramsdellite. Its impact,
death, sight and silent-player filters define a spectator-selected
cohort. One person per death and responder. The fallen teammate had
one estimated rival on screen at impact, then died to that rival
within half a second. Checkpoints are at the first four-tick sample
at or after ally death and 8, 16, 24 or 32 ticks later, separately.
At each checkpoint require both responder and killer alive, round
open and no sampled same-rival sight by the responder so far. Rival
identity and state only define the cohort and outcomes. No live advice.

Forecast a turn exceeding five degrees in either direction over 16
ticks. Early death, missing pose and round end before the sample count
as neither. Late_line means first estimated same-rival sight strictly
after the turn window, by tick 64 from the reading. Late_ordered also
requires first firearm shot after the reading strictly after that
sight, within 32 ticks of it and by tick 64. The shot may target someone
else. All rows count, including earlier sightings and competing events.
Late_fire similarly requires first shot after tick 16. Line, Fire and
Ordered include the first quarter second. Survival, return gun kill
on the rival (Trade) and damage are by tick 96 from the ally death or
earlier round end. Safe is Ordered with survival. Win counts per row.
Geometry, smoke, flash, camera and anonymous hearing are demo proxies.
No knowledge of intent, perception, communication or causality follows.

Path is Ramsdellite's friendly geometry, movement, resource and public
state controls plus gunfire occupancy and signed motion. Direct adds
presence and relative cosine and sine of the latest anonymous gunfire
sector. Gun uses Hausmannite projected coverage and all-bin gunfire
summaries. Unsigned_bearing drops sine from Direct. Neighbour substitutes
the nearest other living teammate's sector if available. Stale uses
the report at the ally death checkpoint. Each feature group remains
frozen at the current reading. Standardization, twofold feature scale,
22-step logistic fits and holdouts match Ramsdellite.

Gate is the forecast probability of no turn, positive and negative.
Fit the signed marginals separately and rescale if their sum exceeds
one. Gated fits the outcome conditional on turn, including signed
interactions with movement, gaze and bearing. During training the
realized turn selects a branch. Average all three hypothetical
branches using the predicted probabilities at every held reading.
Unsigned retains only whether a turn happens in the conditional fit.
Flip swaps predicted signs during inference. No held future observation
enters predictions. Mediated fits the conditional head on Path without
bearing and routes the latest sector only via the predicted turn.
Compare identical heads routing forecasts made on Path, Unsigned_bearing,
Neighbour or Stale. Shift updates direct Path by only the difference
between routing Direct and Path turn probabilities. None is causal.

Race separates early Line and early closure without Line (either
player dead or round finished), both by tick 16. Estimate both from
Direct and normalize if necessary. In the remaining open branch,
train for later outcomes. Race_turn splits only this open branch by
turn direction, refitting the turn forecast within training opens.
Train a pooled outcome head with branch and interaction features.
Set late Line and late Ordered to zero on both early branches,
force Line on early sight, and preclude Line, Ordered and Safe on
early closure. The other outcomes may occur before closure.

After inspecting the initial fits, add a tactical checkpoint at +16.
Under the Open branch at the end of the turn, does the responder
then face within 20 degrees of any of eight shared points on the
fallen ally's last sampled aim, through static geometry and estimated
smoke and without flash? These are Hausmannite's fixed probes. This
arrival label uses the later friendly pose strictly as a training
target or for evaluation, never as an input to the held forecast.
Arrival requires both Open and this alignment. Compare direct arrival
prediction with forecasting Open then alignment. Approach splits
Open by predicted alignment before averaging outcomes. Approach_turn
first predicts signed turn within Open, then estimates alignment
conditional on turn, holding the final outcome model fixed. Repeat
with no bearing sign, stale and neighbouring listener turn forecasts.
Reached and missed rows describe realized open branches, not a forecast
comparison. They do not establish the player's intention.

Primary comparison at +16 is Gated versus Direct on Late_ordered.
Other targets, ages and controls exploratory. Strict excludes both
teams, event and map. Teams permits the map. Maps excludes map alone.
Positive gain is reference minus model Brier. Series percentile
intervals use 5,000 draws fixing predictions. First uses earliest
qualifying death per round. Calls take first crossing, highest score
then row on ties. Lead is median seconds on hits. Examples print
one-based slots, absolute impact tick and offsets at 64 Hz.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from ramsdelliteview16 import AGES, OUT, bootstrap, data, first, folds, logits, subset
from scipy.special import expit

FILE = OUT / "maghemiteview.csv"
KEYS = ("late_ordered", "late_line", "late_fire", "line", "ordered", "fire", "trade", "survive", "safe", "hit", "win")
FOCUS = ("late_ordered", "late_line", "line", "ordered", "trade", "survive", "win")
SIGNALS = ("direct", "path", "unsigned_bearing", "neighbour", "stale")


def labels(t, y):
    clock = t["when"] + 16
    seen = t["line"] <= clock
    closed = ~seen & (np.minimum.reduce([t["loss"], t["foe_loss"], t["remaining"]]) <= clock)
    active = ~(seen | closed)
    pos = t["future_yaw"] > 5
    neg = t["future_yaw"] < -5
    turn = pos.astype(int) + 2 * neg
    t.update(
        positive=pos,
        negative=neg,
        sign=turn,
        seen=seen,
        closed=closed,
        open=active,
        aligned=abs(t["own"][:, 2]) > 0.1,
        agree=t["own"][:, 2] * t["neighbour"][:, 2] > 0.1,
        conflict=t["own"][:, 2] * t["neighbour"][:, 2] < -0.1,
    )
    y.update(
        late_line=y["line"] & ~seen, late_fire=y["fire"] & (t["answer"] > clock), late_ordered=y["ordered"] & ~seen
    )
    assert not (y["late_line"] & ~active).any()
    assert not (y["late_ordered"] & ~(y["late_line"] & y["late_fire"])).any()
    y.update(turn=turn > 0, toward=(t["own"][:, 2] * np.sign(t["future_yaw"]) > 0.1) & (turn > 0))
    return np.column_stack([y[k] for k in KEYS]).astype(float)


def inputs(t, x):
    path = np.c_[x["pulse"], t["path"]]
    return dict(
        path=path,
        direct=np.c_[path, t["own"]],
        unsigned_bearing=np.c_[path, t["own"][:, :2]],
        neighbour=np.c_[path, t["neighbour"]],
        stale=np.c_[path, t["stale"]],
        gun=x["gun"],
    )


def normalize(q):
    q = q / np.maximum(q.sum(1, keepdims=True), 1)
    return np.c_[(1 - q.sum(1)).clip(0, 1), q]


def scale(x, tr, te):
    mu = x[tr].mean(0)
    sig = x[tr].std(0).clip(0.05)

    def transform(rows):
        return np.c_[np.ones(rows.sum()), 2 * ((x[rows] - mu) / sig).clip(-5, 5)]

    return transform(tr), transform(te)


def branches(t, angular):
    """Every row has three hypothetical turns, all from present-time features."""
    path = t["path"]
    align = np.c_[np.ones(len(path)), np.clip(path[:, 0] / 25, -1, 1), path[:, 2:]]
    if angular:
        align = np.c_[align, t["own"][:, 2]]
    swing = 5 * np.c_[np.ones(len(path)), align]
    turn = np.stack([np.zeros_like(swing), swing, swing * np.r_[1, -np.ones(align.shape[1])]], axis=1)
    return turn


def scenario(a, b, features, tr, te, selected, truth):
    """Training realizes a state. Held rows enumerate all states regardless of their future."""
    actual = features[tr, selected[tr]]
    weights = logits(np.c_[a, actual], truth[tr], steps=22)
    size = a.shape[1]
    return expit((b @ weights[:size])[:, None, :] + features[te] @ weights[size:])


def integrate(outcomes, probabilities):
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-9)
    return (outcomes * probabilities[:, :, None]).sum(1)


def race_features(t, turn, extended):
    n = len(t["r"])
    states = np.tile(6 * np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])[None], (n, 1, 1))
    status = t["seen"].astype(int) + 2 * t["closed"]
    if not extended:
        return states, status
    # Open without a turn, open with either sign, early sight and closed without sight.
    route = np.where(status == 0, t["sign"], status + 2)
    basis = np.concatenate(
        [states[:, [0, 0, 0, 1, 2]], np.concatenate([turn, np.zeros_like(turn[:, :2])], axis=1)], axis=2
    )
    return basis, route


def structural(q):
    q[:, -2:, KEYS.index("late_line")] = 0
    q[:, -2:, KEYS.index("late_ordered")] = 0
    q[:, -2, KEYS.index("line")] = 1
    for name in ("line", "ordered", "safe"):
        q[:, -1, KEYS.index(name)] = 0
    return q


def arrival_labels(t, x):
    """Join 250 ms follow-up poses to initial readings. Use only for labels."""
    key = 100 * t["r"] + 10 * t["j"] + t["i"]
    earlier = np.flatnonzero(t["delay"] == 16)
    follow = np.flatnonzero(t["delay"] == 32)
    assert len(np.unique(key[earlier])) == len(earlier)
    assert len(np.unique(key[follow])) == len(follow)
    order = earlier[np.argsort(key[earlier])]
    ix = order[np.searchsorted(key[order], key[follow])]
    np.testing.assert_array_equal(key[ix], key[follow])
    np.testing.assert_array_equal(t["when"][ix] + 16, t["when"][follow])
    assert x["full"].shape[1] == 61
    # Fixed ray maximum exp(40*(cosine-1)) is column 8 of 18.
    aimed = (x["full"][:, -10] > np.exp(40 * (np.cos(np.deg2rad(20)) - 1))) & ~t["flash"]
    t["already"] = aimed
    t["reached"] = np.zeros(len(key), bool)
    t["reached"][ix] = aimed[follow]
    t["joined"] = np.zeros(len(key), bool)
    t["joined"][ix] = True


def approach_design(t):
    np.testing.assert_array_equal(t["joined"], t["open"])
    features = np.tile(6 * np.r_[np.zeros((1, 3)), np.eye(3)][None], (len(t["r"]), 1, 1))
    branch = t["reached"].astype(int) + 2 * t["seen"] + 3 * t["closed"]
    return features, branch


def estimate(d, t, x, y, age):
    truth = labels(t, y)
    designs = inputs(t, x)
    turn = np.c_[t["positive"], t["negative"]].astype(float)
    old = np.c_[t["seen"], t["closed"]].astype(float)
    signed = branches(t, True)
    unsigned = signed[:, :, :1]
    path = branches(t, False)
    races = [race_features(t, signed, flag) for flag in (False, True)]
    if age == 16:
        approach, assignment = approach_design(t)
        arrival = t["reached"].astype(float)[:, None]
    group, panels = folds(d, t["r"])
    forecasts = {}
    for split, parts in panels.items():
        if split != "strict" and age != 16:
            continue
        pred = {}
        for a, b in parts:
            tr, te = a[group], b[group]
            assert not (tr & te).any()

            def save(name, vector, te=te, pred=pred):
                out = pred.setdefault(name, np.full((len(te), vector.shape[1]), np.nan))
                assert np.isnan(out[te]).all()
                out[te] = vector

            gates = {}
            mats = {}
            direct = {}
            for k, mat in designs.items():
                if age != 16 and k not in ("path", "direct", "gun"):
                    continue
                v, w = scale(mat, tr, te)
                mats[k] = v, w
                if k in SIGNALS:
                    raw = expit(w @ logits(v, turn[tr], steps=22))
                    save("yaw_" + k, raw)
                    gates[k] = normalize(raw)
                beta = logits(v, truth[tr], steps=22)
                direct[k] = expit(w @ beta)
                save(k, direct[k])
            v, w = mats["direct"]
            q = scenario(v, w, signed, tr, te, t["sign"], truth)
            prob = gates["direct"]
            save("gated", integrate(q, prob))
            save("flip", integrate(q, prob[:, [0, 2, 1]]))
            q = scenario(v, w, unsigned, tr, te, t["sign"], truth)
            save("unsigned", integrate(q, prob))
            m, n = mats["path"]
            outcomes = scenario(m, n, path, tr, te, t["sign"], truth)
            via = {k: integrate(outcomes, z) for k, z in gates.items()}
            for key, guess in via.items():
                save("mediated" if key == "direct" else "via_" + key, guess)
            save("shift", (direct["path"] + via["direct"] - via["path"]).clip(0, 1))
            # Separate early events from later sight, avoiding overlap with the measured turn.
            law = normalize(expit(w @ logits(v, old[tr], steps=22)))
            active = t["open"][tr]
            pturn = normalize(expit(w @ logits(v[active], turn[tr][active], steps=22)))
            prob5 = np.c_[law[:, :1] * pturn, law[:, 1:]]
            for name, (basis, box), pr in zip(("race", "race_turn"), races, (law, prob5), strict=True):
                outcomes = structural(scenario(v, w, basis, tr, te, box, truth))
                save(name, integrate(outcomes, pr))
            if age == 16:
                # Hold the final outcome model fixed while substituting only turn estimates.
                final = structural(scenario(v, w, approach, tr, te, assignment, truth))
                save("aim_direct", expit(w @ logits(v, arrival[tr], steps=22)))
                base = expit(w @ logits(v[active], arrival[tr][active], steps=22))
                next_pose = scenario(v[active], w, signed, tr & t["open"], te, t["sign"], arrival)
                rates = {"pose": base, "signed": integrate(next_pose, pturn)}
                for k in ("unsigned_bearing", "neighbour", "stale"):
                    m, n = mats[k]
                    prob = normalize(expit(n @ logits(m[active], turn[tr][active], steps=22)))
                    rates[k] = integrate(next_pose, prob)
                for name, rate in rates.items():
                    covered = law[:, :1] * rate
                    save("aim_" + name, covered)
                    weights = np.c_[law[:, :1] - covered, covered, law[:, 1:]]
                    tag = {"pose": "approach", "signed": "approach_turn"}.get(name, "approach_" + name)
                    save(tag, integrate(final, weights))
        assert all(np.isfinite(q).all() and (q >= -1.0e-8).all() and (q <= 1 + 1.0e-8).all() for q in pred.values())
        forecasts[split] = pred
        print(
            "age",
            age,
            "split",
            split,
            "late ordered",
            len(truth),
            {
                k: round(float(((p[:, 0] - truth[:, 0]) ** 2).mean()), 7)
                for k, p in pred.items()
                if not k.startswith(("yaw_", "aim_"))
            },
            flush=True,
        )
    return truth, forecasts


def summary(d, t, y, truth, forecasts, age, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    ix = first(r, clock, np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[ix] + t["j"][ix])
    group = dict(all=r >= 0, first=fst)
    if age == 16:
        group.update(
            unfired=~t["volley"],
            offaxis=t["aligned"],
            conflict=t["conflict"],
            agreement=t["agree"],
            bearing=t["gun"],
            t=t["side"] == 0,
            ct=t["side"] == 1,
        )
    for scope, mask in group.items():
        if mask.sum() == 0:
            continue
        meta = dict(scope=scope, n=mask.sum(), age=age)
        rows.append(
            dict(
                kind="counts",
                **meta,
                rounds=len(np.unique(r[mask])),
                **{k: v[mask].sum() for k, v in y.items()},
                **{k: t[k][mask].sum() for k in ("positive", "negative", "closed", "seen", "open")},
            )
        )
        ci = bootstrap(d, r[mask])
        for split, p in forecasts.items():
            if split != "strict" and scope not in ("all", "first"):
                continue
            yaw = np.c_[t["positive"], t["negative"]]
            own = ((p["yaw_direct"] - yaw) ** 2).mean(1)
            for k in ("path", "unsigned_bearing", "neighbour", "stale"):
                if "yaw_" + k not in p:
                    continue
                ref = ((p["yaw_" + k] - yaw) ** 2).mean(1)
                rows.append(
                    dict(
                        kind="turn",
                        **meta,
                        split=split,
                        model="direct",
                        ref=k,
                        target="yaw",
                        score=own[mask].mean(),
                        base=ref[mask].mean(),
                        **ci((ref - own)[mask]),
                    )
                )
            if age == 16 and scope in ("all", "first"):
                for tag, other in (
                    ("signed", "direct"),
                    ("pose", "direct"),
                    ("signed", "pose"),
                    ("signed", "unsigned_bearing"),
                    ("signed", "neighbour"),
                    ("signed", "stale"),
                ):
                    actual = t["reached"][mask]
                    forecast = p["aim_" + tag][mask, 0]
                    loss = (forecast - actual) ** 2
                    baseline = (p["aim_" + other][mask, 0] - actual) ** 2
                    rows.append(
                        dict(
                            kind="arrival",
                            **meta,
                            split=split,
                            model=tag,
                            ref=other,
                            target="alignment",
                            score=loss.mean(),
                            base=baseline.mean(),
                            pred=forecast.mean(),
                            observed=actual.mean(),
                            hits=actual.sum(),
                            **ci(baseline - loss),
                        )
                    )
            main = [("gated", "direct"), ("race_turn", "race"), ("mediated", "via_path")]
            tests = list(main)
            if scope in ("all", "first"):
                tests.extend([("race_turn", "direct"), ("gated", "unsigned"), ("shift", "path")])
            if scope == "all":
                tests.extend([("gated", "flip"), ("mediated", "direct"), ("direct", "path"), ("direct", "gun")])
            if age == 16 and scope in ("all", "first"):
                tests.extend([("mediated", "via_" + k) for k in ("neighbour", "stale", "unsigned_bearing")])
                tests.extend([("approach_turn", "approach"), ("approach_turn", "direct"), ("approach", "race")])
                if scope == "all" and split == "strict":
                    tests.extend(
                        [("approach_turn", "approach_" + k) for k in ("neighbour", "stale", "unsigned_bearing")]
                    )
                if scope == "all":
                    tests.extend([("direct", k) for k in ("neighbour", "stale", "unsigned_bearing")])
            for tag, ref in tests:
                keys = FOCUS if age == 16 and scope == "all" else ("late_ordered", "late_line")
                if age == 16 and scope in ("all", "first") and (tag, ref) in main:
                    keys = KEYS
                if age != 16 and scope == "all" and (tag, ref) in main:
                    keys = ("late_ordered", "late_line", "line", "ordered", "trade", "win")
                for target in keys:
                    col = KEYS.index(target)
                    q = p[tag][mask, col]
                    label = truth[mask, col]
                    one = (q - label) ** 2
                    other = (p[ref][mask, col] - label) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            **meta,
                            target=target,
                            split=split,
                            model=tag,
                            ref=ref,
                            score=one.mean(),
                            base=other.mean(),
                            pred=q.mean(),
                            observed=label.mean(),
                            hits=label.sum(),
                            **ci(other - one),
                        )
                    )


def angles(t, p, rows):
    # Descriptive realized sequence on the same full denominator within each group.
    cosine = t["own"][:, 1]
    strength = t["own"][:, 2]
    side = (strength > 0.1).astype(int) + 2 * (strength < -0.1)
    n = len(side)
    on = t["aligned"]
    truth = (side == t["sign"]) & on
    for name in SIGNALS:
        raw = p["yaw_" + name]
        q = normalize(raw)[np.arange(n), side]
        for tag, m in dict(
            offaxis=on, conflict=t["conflict"], front=on & (cosine >= 0), rear=on & (cosine < 0)
        ).items():
            rows.append(
                dict(
                    kind="angle",
                    age=16,
                    scope=tag,
                    model=name,
                    target="toward",
                    n=m.sum(),
                    hits=truth[m].sum(),
                    pred=q[m].mean(),
                    observed=truth[m].mean(),
                    score=((q[m] - truth[m]) ** 2).mean(),
                )
            )


def alerts(d, t, y, p, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for target, cuts, lag in (
        ("late_line", (0.15, 0.25, 0.35), "line"),
        ("late_ordered", (0.08, 0.15, 0.22), "answer"),
        ("ordered", (0.15, 0.25), "answer"),
        ("trade", (0.1, 0.2), "foe_loss"),
    ):
        for model in ("direct", "gated", "race_turn"):
            q = p[model][:, KEYS.index(target)]
            for lo, hi in pairwise((0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.01)):
                use = (q >= lo) & (q < hi)
                if use.any():
                    rows.append(
                        dict(
                            kind="calibration",
                            scope="all",
                            age=16,
                            split="strict",
                            model=model,
                            target=target,
                            cut=lo,
                            n=use.sum(),
                            hits=y[target][use].sum(),
                            pred=q[use].mean(),
                            observed=y[target][use].mean(),
                        )
                    )
            for cut in cuts:
                idx = first(r, clock, q, q >= cut)
                if not len(idx):
                    continue
                hits = idx[y[target][idx]]
                lead = (t[lag][hits] - t["when"][hits]) / 64
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        age=16,
                        split="strict",
                        model=model,
                        target=target,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=q[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        support=y["safe"][hits].sum(),
                        trade_hits=y["trade"][hits].sum(),
                        turned=y["toward"][hits].sum(),
                    )
                )
                if (target, model, cut) != ("late_ordered", "gated", 0.08):
                    continue
                for side in (0, 1):
                    ids = idx[(t["side"][idx] == side) & ~t["volley"][idx] & t["aligned"][idx]]
                    for label, good in dict(
                        trade=y[target] & y["trade"], hit=y[target] & ~y["trade"], miss=~y[target]
                    ).items():
                        sub = ids[good[ids]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(q[sub] - p["direct"][sub, 0])]
                        desc = d.iloc[r[a]]
                        sign = 0 if t["own"][a, 2] > 0 else 1
                        print(
                            "example",
                            label,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if side else "T",
                            "ally,responder",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            "p",
                            {k: round(float(p[k][a, 0]), 4) for k in ("direct", "gated", "race_turn")},
                            "turn",
                            round(float(p["yaw_direct"][a, sign]), 4),
                            round(float(t["future_yaw"][a]), 2),
                            "direction",
                            1 if sign == 0 else -1,
                            {k: int(t[k][a]) for k in ("death", "when", "line", "answer", "foe_loss", "loss")},
                            "safe",
                            y["safe"][a],
                            "win",
                            y["win"][a],
                            flush=True,
                        )


def main():
    d, t, y, x = data()
    arrival_labels(t, x)
    rows = []
    for age in AGES:
        mask = t["delay"] == age
        q, w, v = [subset(obj, mask) for obj in (t, x, y)]
        truth, p = estimate(d, q, w, v, age)
        summary(d, q, v, truth, p, age, rows)
        if age == 16:
            for scope, m in dict(
                reached=q["reached"],
                missed=q["open"] & ~q["reached"],
                new_reach=q["reached"] & ~q["already"],
                lost=q["open"] & ~q["reached"] & q["already"],
            ).items():
                rows.append(
                    dict(kind="phase", scope=scope, age=16, n=m.sum(), **{k: label[m].sum() for k, label in v.items()})
                )
            raw = p["strict"]["yaw_direct"]
            score = ((raw - np.c_[q["positive"], q["negative"]]) ** 2).mean()
            assert abs(score - 0.137646) < 1.0e-6
            angles(q, p["strict"], rows)
            alerts(d, q, v, p["strict"], rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "age", "scope", "model", "target", "split", "ref", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query(
            "kind=='brier' and scope=='all' and split=='strict' and age==16 and target in ('late_ordered','late_line')"
        )[["target", "model", "ref", "score", "base", "gain", "low", "high"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
