"""Wavellite. Which third player interrupts a prospective encounter?

Development only. Keep all unique quiet pairs from Variscite. The two
opponents A and B are within 800 units, at least one has two nearby
opponents and no static ray to any enemy. Neither fired a gun nor took
or dealt opposing HP damage in the last second. A clean interruption
means no such activity by either on ticks 1..63 and the first opposing
HP involving either on ticks 64..192 is a unique incoming gun hit from
a third player. Earlier, tied, missing and outgoing hits use null, as
does A wounding B first or vice versa. No future filtering. A third
player can already be shooting. All_quiet also requires the third player
not to fire, inflict or receive opposing HP during ticks 1..63. Fresh
additionally requires no such activity by the outsider in the last second.
Past activity may filter candidates. Future activity only defines labels.

Fixed primary before scoring. Strict held-series nine-state summed Brier
for naming the incoming gun link. Four possible attackers of A and four
of B, plus null. The same Arrival-style occurrence probability times
conditional timing probability for both. Compare conditional assignment
from current geometry, gun readiness, earlier cues and aim vs addition
of movement projections through one second, including lateral lanes. Fit identity only on clean
training interruptions, integrate before scoring. Static includes
weapon and pose cues. Back reverses motion projections, Wrong cycles
projected features among other living attackers of the SAME endpoint,
fixed for a sole candidate. Lateral adds only lateral probes to Static. These are replay opportunities and cannot
establish intention, perception or that a duel would have taken place.

Other comparisons exploratory. Outside timing uses Variscite's Rival
features for P(outsider first) times P(no early activity | outsider
first). Ignoring lead drops the second factor only. Race models P(first
pair or outsider HP) and P(outsider | that event), then the same two
timing heads. Alternative incoming cues add candidate-specific predicted
sightline summaries. Link the race back to Variscite's original clean
duel target, including the unchanged Fan direction and Arrival timing
head. Fractional statements about conditional identity are diagnostics.
Conversion means first shooter kills the same victim by gun on the hit
or within two seconds. Compare a conditional conversion head using the
specific prospective link to a constant training conversion fraction.
Fresh estimates source quietness using the proposed link only. Prior
removes previously active candidates without adjusting for early action.
Before on wound ignores pair lead. Before on Fresh ignores outsider lead.
After seeing many early calls, Branch assigns an outsider source on all
observed outside hits, then models early disqualification separately for
each hypothetical source using its own projection and Rival cues. Pool
instead reuses one global timing probability for these assignments.
Swap reassigns those timing prices to a living ally of the attacker.
Branch on joint holds original duel forecasts fixed. If total mass
exceeds one on the independent forecasts, renormalize. Hit and conversion assignment estimates are
conditional diagnostics. A clock-only sensitivity scores the first pair
at each distinct pause. All participants stay in the main denominator.

Every development pair has equal weight. Multiple pairs can share an
actual shot, player or clock. Strict held splits exclude event, map and
teams. Map, team and extra transfer tests overlap. Positive gains lower
loss, intervals resample series holding predictions fixed. Calls keep
one alert per round at the first clock passing a threshold and use that
clock's highest forecast. Budget100 is retrospective. Report time from
the pause to the first action of either partner and to the first HP among
correct calls. Diversion scores the original Arrival pair and the highest
probability outsider on those exact pairs. Backup measures whether adding
one specific outside link would cover additional outcomes per original
pair alert. It is a second guess on every alert, never an inferred change
of target or a free switch. Printed side slots are 1-based.
"""

import numpy as np
import pandas as pd
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from quincecue16 import odds
from scipy.optimize import minimize
from scipy.special import expit, softmax
from teakcue16 import stats
from variscitecue16 import data


def participants(d):
    a, b = d["a"], d["b"]
    n = len(a)
    target = np.repeat(np.c_[a, b], 4, axis=1)
    side = np.arange(5)[None, None, :] + 5 * (1 - np.c_[a, b][:, :, None] // 5)
    outside = side[side != np.c_[b, a][:, :, None]].reshape(n, 8)
    assert np.all((outside != a[:, None]) & (outside != b[:, None]))
    device = d["indices"][:, None]
    ij = outside * 5 + target % 5
    with np.load(OUT / "edgeboard-local.npz") as f:
        valid = f["valid"][device, ij].astype(bool)
    assert valid[:, :4].sum(1).min() >= 1
    candidates = np.arange(8)
    peer = np.tile(candidates, (n, 1))
    for offset in (0, 4):
        ok = valid[:, offset : offset + 4]
        for count in range(2, 5):
            row, col = np.where(ok & (ok.sum(1) == count)[:, None])
            peer[row, col + offset] = np.roll(col.reshape(-1, count), 1, axis=1).ravel() + offset
    d.update(source=outside, target=target, valid=valid, peer=peer)


def annotate(d):
    # Check the earliest injury in the original event stream, including
    # non-gun damage and same-tick ties with another player.
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(d["r"])
    prior_actor = np.zeros((n, 8), bool)
    fire = np.full(n, 999)
    kill = fire.copy()
    prior = np.zeros(n, bool)
    label = np.full(n, 8)
    affected = np.arange(n)
    for _, index in pd.Series(affected).groupby(d["indices"][affected]):
        h = index.to_numpy()
        k = h[0]
        r = d["r"][k]
        i, j = np.searchsorted(ev[:, 0], [r, r + 1])
        _, t, src, dst, gun, kind, hp = ev[i:j].T
        dt = t - d["tick"][k]
        hurt = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (hp > 0) & (kind == 0)
        shots = (gun == 1) & (kind == 2)
        history = (dt >= -63) & (dt <= 0)
        recent = np.zeros(10, bool)
        recent[src[(hurt | shots) & history]] = True
        recent[dst[hurt & history]] = True
        prior_actor[h] = recent[d["source"][h]]
        for k in h[(d["hp"][h] <= 192) & ~d["any"][h]]:
            a, b = d["a"][k], d["b"][k]
            when = d["hp"][k]
            first = hurt & (dt == when) & ((src == a) | (src == b) | (dst == a) | (dst == b))
            hit = np.flatnonzero(first)[0]
            s, v = src[hit], dst[hit]
            other = (s != a and s != b) and (v in (a, b))
            if not other or not ((src[first] == s) & (dst[first] == v) & (gun[first] == 1)).all():
                continue
            label[k] = np.flatnonzero(d["source"][k] == s)[0]
            assert d["target"][k, label[k]] == v and d["valid"][k, label[k]]
            use = ((shots | hurt) & (src == s)) | (hurt & (dst == s))
            fire[k] = dt[use & (dt > 0)].min()
            prior[k] = (use & (dt >= -63) & (dt <= 0)).any()
            same = (kind == 1) & (src == s) & (dst == v) & (gun == 1)
            kill[k] = dt[same & (dt >= when) & (dt <= when + 128)].min(initial=999)
    outside = label != 8
    yes = outside & ~d["early"]
    assert not (outside & d["any"]).any()
    assert np.all(fire[yes] <= d["hp"][yes])
    np.testing.assert_array_equal(prior[outside], prior_actor[np.where(outside)[0], label[outside]])
    fresh = yes & (fire >= 64) & ~prior
    print("fresh", fresh.sum(), flush=True)
    d.update(
        fire=fire,
        prior=prior,
        prior_actor=prior_actor,
        fresh=fresh,
        confirm=kill < 999,
        death_out=kill,
        outside=outside,
        intercept=yes,
        whom=label,
    )
    print(
        "outsider",
        outside.sum(),
        "clean",
        yes.sum(),
        "clean all",
        (yes & (fire >= 64)).sum(),
        "deaths",
        (yes & (kill < 999)).sum(),
        "incoming first A / B",
        (yes & (label < 4)).sum(),
        (yes & (label >= 4)).sum(),
        flush=True,
    )


def axes(d):
    k = d["indices"][:, None]
    i, j = d["source"], d["target"]
    ij = 5 * i + j % 5
    pair = 5 * np.minimum(i, j) + np.maximum(i, j) - 5
    with np.load(OUT / "edgeboard-local.npz") as f:
        s = f["state"][k, ij]
        c = f["cue"][k, ij]
        forward = f["forward"][k, ij]
        reverse = f["reverse"][k, ij]
        lateral = f["side"][k, ij]
    with np.load(OUT / "triggerpath-local.npz") as f:
        ahead = f["x"][k, pair]
        behind = f["back"][k, pair]
    static = np.concatenate(
        [
            s[:, :, [0, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]],
            c[:, :, [0, 2, 4, 5, 8, 9]],
            np.broadcast_to(np.arange(8) < 4, i.shape)[:, :, None],
        ],
        axis=2,
    )

    def projection(g, v):
        return np.concatenate([g[:, :, 1:], v[:, :, [0, 1, 3, 4, 5, 6]], lateral[:, :, [0, 1, 4, 5, 8, 9]]], axis=2)

    path = projection(ahead, forward)
    back = projection(behind, reverse)
    displaced = path[np.arange(len(i))[:, None], d["peer"]]
    views = dict(
        static=static,
        lateral=np.concatenate([static, lateral[:, :, [0, 1, 4, 5, 8, 9]]], 2),
        paths=np.concatenate([static, path], 2),
        wrong=np.concatenate([static, displaced], 2),
        back=np.concatenate([static, back], 2),
    )
    # Use total, strongest and secondary pressure on both endpoints.
    threats = np.stack(
        [
            s[:, :, 11] * s[:, :, 16],
            s[:, :, 0] * s[:, :, 2],
            s[:, :, 9],
            s[:, :, 10],
            c[:, :, 0] * s[:, :, 0],
            ahead[:, :, 4],
            ahead[:, :, 5],
            ahead[:, :, 8],
            ahead[:, :, 2],
            lateral[:, :, 8],
        ],
        2,
    )
    peak = threats.max(1)
    total = threats.sum(1)
    summary = np.c_[peak, np.log1p(total * 5), np.minimum(threats[:, :4].max(1), threats[:, 4:].max(1))[:, [1, 5, 7]]]
    return views, summary


def choice(z, d, train, test, penalty=80, all_hits=False):
    # Conditional softmax. One correct source among living opponents.
    y = train & d["outside" if all_hits else "intercept"]
    valid = d["valid"][y]
    g = z[y].astype(float)
    raw = g[valid]
    mean = raw.mean(0)
    sd = raw.std(0)
    scale = np.where(sd < 1e-5, 1, sd)
    u = ((g - mean) / scale).clip(-6, 6)
    truth = np.eye(8)[d["whom"][y]]
    vec = u.reshape(-1, u.shape[-1])

    def loss(beta):
        logits = np.where(valid, (vec @ beta).reshape(valid.shape), -np.inf)
        p = softmax(logits, axis=1)
        objective = -np.log(p[truth > 0].clip(min=1e-14)).sum() + 0.5 * penalty * (beta @ beta)
        return objective, (p - truth).ravel() @ vec + penalty * beta

    result = minimize(loss, np.zeros(vec.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-9})
    assert result.success
    q = ((z[test] - mean) / scale).clip(-6, 6)
    scores = q @ result.x
    return softmax(np.where(d["valid"][test], scores, -np.inf), axis=1)


def convert(z, d, train, test, fresh=False):
    # The model receives every proposed edge, never the actual source
    # outside training. Keep score zero on dead candidates.
    fit = np.where(train & d["intercept"] & (~d["prior"] if fresh else True))[0]
    raw = z[fit, d["whom"][fit]].astype(float)
    mean = raw.mean(0)
    sd = raw.std(0)
    scale = np.where(sd < 1e-5, 1, sd)
    x = np.c_[np.ones(len(raw)), ((raw - mean) / scale).clip(-6, 6)]
    beta = logistic(x, d["fresh" if fresh else "confirm"][fit], penalty=80)
    q = ((z[test] - mean) / scale).clip(-6, 6)
    return expit(beta[0] + q @ beta[1:])


def source_time(z, d, r, train, test):
    # Price the arrival of a specific outsider, including risk of an
    # early shot by a partner engaging someone else.
    a = np.where(train & d["outside"])[0]
    b = np.where(test)[0]
    o = d["whom"][a]
    observed = np.c_[r[a], z[a, o]]
    center = observed.mean(0)
    sd = observed.std(0)
    scale = np.where(sd < 1e-5, 1, sd)
    x = np.c_[np.ones(len(a)), ((observed - center) / scale).clip(-6, 6)]
    beta = logistic(x, d["intercept"][a], penalty=80)
    data = np.concatenate([np.broadcast_to(r[b, None], (len(b), 8, r.shape[1])), z[b]], 2)
    return expit(beta[0] + ((data - center) / scale).clip(-6, 6) @ beta[1:])


def probabilities(d, x, views, summary, split):
    tr, te = d["folds"][split]
    keep = te.any(0)
    assert te.sum() == keep.sum()
    n = len(keep)
    outside = d["outside"]
    pair = d["any"]
    union = outside | pair
    pzero = np.zeros(n)
    outsider = {key: pzero.copy() for key in ["before", "arrival", "race", "aware", "complete"]}
    meeting = {key: pzero.copy() for key in ["arrival", "race", "aware", "complete"]}
    names = ["static", "paths"]
    if split == "strict":
        names.extend(["wrong", "back", "lateral"])
    assign = {key: np.zeros((n, 8)) for key in names}
    price = {key: np.zeros((n, 8)) for key in ["average", "paths", "static"]}
    quiet = {key: np.zeros((n, 8)) for key in ["static", "paths"]}
    branches = {key: np.zeros((n, 8)) for key in ("pool", "branch", "swap")}
    side = np.zeros((n, 2))
    r = x["rival"]
    expanded = np.c_[r, summary]
    for a, b in zip(tr, te, strict=True):
        if not b.any():
            continue
        assert not (a & b).any()
        name = odds(x["fan"], a & d["yes"], b, d["forward"])
        side[b] = np.c_[name, 1 - name]
        for key in names:
            assign[key][b] = choice(views[key], d, a, b)
        for key in ("static", "paths"):
            price[key][b] = convert(views[key], d, a, b)
            quiet[key][b] = convert(views[key], d, a, b, fresh=True)
        price["average"][b] = d["confirm"][a & d["intercept"]].mean()
        qa = odds(r, a & outside, b, d["intercept"])
        qp = odds(r, a & pair, b, d["yes"])
        first = odds(r, a, b, outside)
        raw = choice(views["paths"], d, a, b, all_hits=True) * first[:, None]
        timing = source_time(views["paths"], d, r, a, b)
        branches["pool"][b] = raw * qa[:, None]
        branches["branch"][b] = raw * timing
        branches["swap"][b] = raw * timing[np.arange(len(raw))[:, None], d["peer"][b]]
        outsider["before"][b] = first
        outsider["arrival"][b] = first * qa
        meeting["arrival"][b] = odds(r, a, b, pair) * qp
        both = odds(r, a, b, union)
        which = odds(r, a & union, b, outside)
        outsider["race"][b] = both * which * qa
        meeting["race"][b] = both * (1 - which) * qp
        both = odds(expanded, a, b, union)
        which = odds(expanded, a & union, b, outside)
        outsider["aware"][b] = both * which * qa
        meeting["aware"][b] = both * (1 - which) * qp
        outsider["complete"][b] = both * which * odds(expanded, a & outside, b, d["intercept"])
        meeting["complete"][b] = both * (1 - which) * odds(expanded, a & pair, b, d["yes"])
    for q in assign.values():
        np.testing.assert_allclose(q.sum(1), keep)
        assert (q[~d["valid"]] == 0).all()
    for key in ("race", "aware", "complete"):
        assert (outsider[key] + meeting[key] <= 1 + 1e-8).all()
    hit = {key: p * outsider["arrival"][:, None] for key, p in assign.items()}
    for key in ("before", "race", "aware", "complete"):
        hit[key] = assign["paths"] * outsider[key][:, None]
    hit.update(branches)
    duel = {key: side * q[:, None] for key, q in meeting.items()}
    kill = {key: q * hit["paths"] for key, q in price.items()}
    fresh = {key: hit[key] * rate * (~d["prior_actor"]) for key, rate in quiet.items()}
    for key, values in branches.items():
        fresh[key] = values * quiet["paths"] * (~d["prior_actor"])
    kill["branch"] = hit["branch"] * price["paths"]
    fresh["prior"] = hit["paths"] * (~d["prior_actor"])
    fresh["before"] = hit["paths"]
    fresh["fixed"] = hit["paths"] * quiet["static"] * (~d["prior_actor"])
    joint = {
        key: np.c_[duel[key], assign["paths"] * outsider[key][:, None]]
        for key in ("arrival", "race", "aware", "complete")
    }
    print("arrival joint >1", split, int((joint["arrival"].sum(1) > 1).sum()), flush=True)
    # Two separate binary fits need not produce subunit mass.
    joint["branch"] = np.c_[duel["arrival"], hit["branch"]]
    for key in ("arrival", "branch"):
        joint[key] /= np.maximum(1, joint[key].sum(1, keepdims=True))
    return keep, dict(wound=hit, conversion=kill, duel=duel, joint=joint, fresh=fresh)


def targets(d):
    outsider = np.where(d["intercept"], d["whom"], 8)
    death = np.where(d["confirm"], outsider, 8)
    pair = np.where(d["yes"], (~d["forward"]).astype(int), 2)
    joint = np.where(d["yes"], pair, 2 + outsider)
    return dict(wound=outsider, conversion=death, duel=pair, joint=joint, fresh=np.where(d["fresh"], outsider, 8))


def evaluate(d, bank, split, test, rows):
    for target, label in targets(d).items():
        probs = bank[target]
        count = next(iter(probs.values())).shape[1]
        truth = np.eye(count + 1)[label]
        event = label < count
        scoring = {}
        for name, p in probs.items():
            total = p.sum(1)
            assert (p >= 0).all() and (total <= 1 + 1e-8).all()
            complete = np.c_[p, 1 - total]
            correct = p.argmax(1) == label
            loss = ((complete - truth) ** 2).sum(1)
            rank = p / total[:, None].clip(min=1e-12)
            conditional = ((rank - truth[:, :-1]) ** 2).sum(1)
            nll = -np.log((truth * complete).sum(1).clip(min=1e-10))
            scoring[name] = dict(
                brier=loss, occurrence=(total - event) ** 2, nll=nll, choice=conditional, error=(~correct).astype(float)
            )
        if target == "wound":
            pairs = [(k, "paths") for k in ("static", "wrong", "back", "before", "lateral")]
            pairs.extend(("paths", k) for k in ("race", "aware", "complete"))
        elif target == "fresh":
            pairs = [(k, "paths") for k in ("static", "before", "prior", "fixed")]
        elif target == "conversion":
            pairs = [("average", "paths"), ("static", "paths")]
        else:
            pairs = [("arrival", k) for k in ("race", "aware", "complete")]
        if target != "duel":
            pairs.append(("arrival" if target == "joint" else "paths", "branch"))
        if target in ("wound", "fresh"):
            pairs.extend([("pool", "branch"), ("swap", "branch")])
        for ref, key in pairs:
            if ref not in scoring:
                continue
            for task, allscore in scoring[key].items():
                if task in ("choice", "error") and not (
                    key == "branch" or (key == "paths" and ref != "before") or target == "joint"
                ):
                    continue
                m = test & event if task in ("choice", "error") else test
                u, v = scoring[ref][task][m], allscore[m]
                rec = dict(
                    split=split,
                    target=target,
                    task=task,
                    model=key,
                    ref=ref,
                    n=m.sum(),
                    events=event[m].sum(),
                    base=u.mean(),
                    score=v.mean(),
                    gain=(u - v).mean(),
                    correct=(probs[key][m].argmax(1) == label[m]).sum(),
                    old=(probs[ref][m].argmax(1) == label[m]).sum(),
                    forecast=probs[key][m].sum(1).mean(),
                    previous=probs[ref][m].sum(1).mean(),
                    **stats(d["frame"].loc[m], u - v),
                )
                rows.append(rec)
                if task == "brier" and ref == "static" and key == "paths":
                    keep = np.unique(d["indices"][m], return_index=True)[1]
                    idx = np.flatnonzero(m)[keep]
                    rows.append(
                        dict(
                            split=split,
                            target=target,
                            task="clock",
                            model=key,
                            ref=ref,
                            n=len(idx),
                            events=event[idx].sum(),
                            base=u[keep].mean(),
                            score=v[keep].mean(),
                            gain=(u[keep] - v[keep]).mean(),
                            **stats(d["frame"].iloc[idx], u[keep] - v[keep]),
                        )
                    )
                if (
                    task == "brier" and (split == "strict" or ref == "static" or (key == "branch" and ref == "paths"))
                ) or (task == "error" and split == "strict" and target == "wound"):
                    print(
                        split,
                        target,
                        task,
                        ref,
                        key,
                        rec["old"],
                        rec["correct"],
                        *[round(rec[k], 7) for k in ("base", "score", "gain", "series_low", "series_high")],
                        flush=True,
                    )


def pilot(d, bank, split, test, rows):
    # A shared candidate set regardless of whether a response occurs.
    # The strongest named score per pause can refer to the same shot
    # through different candidate pairs. Keep only one such pair.
    y = targets(d)
    eligible = np.where(test)[0]
    r = d["r"]
    tick = d["tick"]
    duel = bank["duel"]["arrival"].sum(1)

    def first(ids):
        idx = ids[np.lexsort((tick[ids], r[ids]))]
        return idx[np.unique(r[idx], return_index=True)[1]]

    def leading(q):
        idx = eligible[np.lexsort((eligible, -q[eligible], d["indices"][eligible]))]
        return idx[np.unique(d["indices"][idx], return_index=True)[1]]

    def example(k, reason, q, who):
        v = who[k]
        actual = d["whom"][k]
        lab = d["frame"].iloc[k]
        row = (lab.demo, lab["round"], lab.seconds, r[k], tick[k], slot(d["a"][k]), slot(d["b"][k]))
        outside = (slot(d["source"][k, v]), slot(d["target"][k, v]))
        real = None if actual == 8 else (slot(d["source"][k, actual]), slot(d["target"][k, actual]))
        print(
            "example",
            reason,
            *row,
            "pred",
            *outside,
            "P",
            round(q[k], 4),
            "static",
            round(bank["wound"]["static"][k, v], 4),
            "duel",
            round(duel[k], 4),
            "real",
            real,
            *[d[key][k] for key in ("prior", "fire", "lead", "hp", "death_out")],
            flush=True,
        )

    for target in ("wound", "fresh", "conversion"):
        main = bank[target]
        for name, p in main.items():
            if name in ("aware", "race") or (split != "strict" and name not in ("paths", "static", "branch")):
                continue
            who = p.argmax(1)
            q = p.max(1)
            if split == "strict" and name in ("paths", "branch"):
                bins = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])
                mask = np.digitize(q, bins) - 1
                for j in np.unique(mask[test]):
                    m = test & (mask == j)
                    rows.append(
                        dict(
                            split=split,
                            task="calibration",
                            target=target,
                            model=name,
                            cut=bins[j],
                            n=m.sum(),
                            forecast=q[m].mean(),
                            events=(y[target][m] == who[m]).sum(),
                            rate=(y[target][m] == who[m]).mean(),
                        )
                    )
            top = leading(q)
            high = np.zeros(r.max() + 1)
            np.maximum.at(high, r[top], q[top])
            levels = (0.05, 0.1, 0.15, 0.2, 0.3) if split == "strict" else (0.1,)
            rules = [("call", z, first(top[q[top] >= z])) for z in levels]
            z = np.sort(high)[-100]
            assert z > 0
            rules.append(("budget100", z, first(top[q[top] >= z])))
            if name in ("paths", "static", "branch"):
                joint = np.maximum(main["static"].max(1), main["paths"].max(1))
                pause = leading(joint)
                for cut in (0.1, 0.2):
                    same = first(pause[joint[pause] >= cut])
                    lookup = np.zeros(d["indices"].max() + 1, int)
                    lookup[d["indices"][top]] = top
                    ids = lookup[d["indices"][same]]
                    assert np.array_equal(d["indices"][same], d["indices"][ids])
                    rules.append(("matched", cut, ids))
            for method, cut, ids in rules:
                if len(ids) == 0:
                    continue
                correct = who == y[target]
                ok = ids[correct[ids]]
                all_clean = d["intercept"] & (d["fire"] >= 64)
                outsider_good = (d["whom"] == who) & d["intercept"]
                rec = dict(
                    task=method,
                    split=split,
                    target=target,
                    model=name,
                    cut=cut,
                    n=len(ids),
                    events=len(ok),
                    false=len(ids) - len(ok),
                    rate=len(ok) / len(ids),
                    forecast=q[ids].mean(),
                    clean_link=outsider_good[ids].sum(),
                    quiet_link=(outsider_good[ids] & all_clean[ids]).sum(),
                    fresh_link=(outsider_good[ids] & d["fresh"][ids]).sum(),
                    convert=(outsider_good[ids] & d["confirm"][ids]).sum(),
                    other=d["intercept"][ids].sum() - outsider_good[ids].sum(),
                    early=d["early"][ids].sum(),
                    duel=d["yes"][ids].sum(),
                    null=(~d["early"][ids] & ~d["yes"][ids] & ~d["intercept"][ids]).sum(),
                    action=d["lead"][ok].mean() / 64 if len(ok) else np.nan,
                    three_lead=np.minimum(d["lead"][ok], d["fire"][ok]).mean() / 64 if len(ok) else np.nan,
                    damage=d["hp"][ok].mean() / 64 if len(ok) else np.nan,
                )
                rows.append(rec)
                if split == "strict" and name in ("paths", "branch") and method == "budget100":
                    print(
                        "budget",
                        target,
                        name,
                        *(
                            round(rec[k], 4)
                            for k in ("events", "forecast", "action", "damage", "early", "fresh_link", "convert")
                        ),
                        flush=True,
                    )
                    if target != "fresh" or name != "branch":
                        continue
                    improved = main["static"].argmax(1) != who
                    rank = ids[np.argsort(-q[ids])]
                    for desc, condition in [
                        ("better", correct & improved & d["confirm"]),
                        ("new", correct & (main["paths"].argmax(1) != who)),
                        ("accurate", correct & d["confirm"]),
                        ("wrong", ~correct & d["fresh"]),
                        ("too soon", ~correct & d["early"]),
                        ("original", d["yes"]),
                        ("nothing", d["hp"] > 192),
                        ("long", correct & (d["lead"] >= 112) & (d["fire"] >= 112)),
                    ]:
                        chosen = rank[condition[rank]]
                        if len(chosen):
                            example(chosen[0], desc, q, who)

    # The top candidate of each forecast can differ from the actual
    # outside shooter, even when the incoming timing is correct.
    # At the first pause warranting a conventional Arrival pair call,
    # how often is an outsider actually first? Use that exact A-B pair.
    top = leading(duel)
    outsider = bank["wound"]["paths"]
    for cut in (0.05, 0.10, 0.20, 0.30):
        ids = first(top[duel[top] >= cut])
        if len(ids):
            action = outsider[ids]
            rows.append(
                dict(
                    task="diversion",
                    target="wound",
                    split=split,
                    model="paths",
                    cut=cut,
                    n=len(ids),
                    events=d["intercept"][ids].sum(),
                    duel=d["yes"][ids].sum(),
                    previous=duel[ids].mean(),
                    forecast=action.sum(1).mean(),
                    correct=(action.argmax(1) == y["wound"][ids]).sum(),
                )
            )
            pair_rank = bank["duel"]["arrival"][ids].argmax(1)
            original = pair_rank == y["duel"][ids]
            for model in ("paths", "static", "branch", "wrong", "back"):
                if model not in bank["wound"]:
                    continue
                p = bank["wound"][model]
                choice = p.argmax(1)
                extra = choice[ids] == y["wound"][ids]
                assert not (extra & original).any()
                rows.append(
                    dict(
                        task="backup",
                        target="wound",
                        split=split,
                        model=model,
                        cut=cut,
                        n=len(ids),
                        events=d["intercept"][ids].sum(),
                        duel=d["yes"][ids].sum(),
                        old=original.sum(),
                        backup=extra.sum(),
                        correct=original.sum() + extra.sum(),
                        forecast=p[ids].max(1).mean(),
                        quiet_link=(extra & (d["fire"][ids] >= 64)).sum(),
                        fresh_link=(extra & d["fresh"][ids]).sum(),
                        convert=(extra & d["confirm"][ids]).sum(),
                        rate=(original | extra).mean(),
                    )
                )
                if model == "paths" and cut in (0.10, 0.30) and split == "strict":
                    static = bank["wound"]["static"].argmax(1)
                    alternate = extra & (static[ids] != choice[ids])
                    for reason, mask in [
                        ("rescued", alternate),
                        ("first", extra & d["fresh"][ids]),
                        ("reversed", ~extra & d["intercept"][ids]),
                    ]:
                        picked = ids[mask]
                        if len(picked):
                            best = picked[np.argmax(duel[picked])]
                            example(best, reason, p.max(1), choice)


def main():
    d, x = data()
    participants(d)
    annotate(d)
    views, summary = axes(d)
    rows = []
    for split in d["folds"]:
        test, bank = probabilities(d, x, views, summary, split)
        evaluate(d, bank, split, test, rows)
        pilot(d, bank, split, test, rows)
    pd.DataFrame(rows).to_csv(OUT / "wavellitecue.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
