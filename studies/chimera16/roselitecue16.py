"""Roselite. Which teammate encounters a projected threat first?

Spectator development study. Start at the close of a living shooter's
first missed gun report 1..16 ticks after their opposing kill. Serandite
probe requires a living teammate and at least one projected open ray
from a rival to that shooter. Choose the rival with greatest peak
incoming alignment times proximity over their projected openings.
This is a pre-outcome forecast clock. Retain no contact and short rounds.

The outcome is the FIRST opposing firearm damage exchange between that
rival and any living member of the shooter's side in the next 64 ticks
or to round end. Either damage direction counts. Split tied first slots
evenly. A teammate here is anyone on that side except the shooter.
An exchange need not be deliberate assistance. No claim that players
could perceive the cues or that a teammate caused a better outcome.

Use Pectolite geometry at +8, +16, +24, +32, +48, +64 ticks after the
miss, accounting for pose age. Continue 8..24 tick displacement with
fixed heading, stance and smoke. Freeze when history is missing, speed
exceeds five units per tick or a static wall blocks eye or body travel
over one unit. Project rival eye to shooter head, torso and shoulders.
For teammate assessment use Serandite's eye or torso clearance and
unobscured torso segment, in both directions. Ignore dynamic cover,
acceleration, hull and smoke holes. Pressure on an open line is
exp(-angle/6-distance/700) with angle to projected torso in degrees.

Activity uses role, angle, distance, HP, equipment, shot, injury and
damage history by candidate through the miss. Static adds current lines
and pressure. Early also uses peak line and pressure up to and including
the first projected shooter opening. Through extends to the last such
opening. Together uses only shooter opening horizons. Later takes the
remainder from the first opening inclusive. Mirror reverses candidate
trajectories in projection order. Full keeps all horizons separately.
Rival and Friendly retain just projected lines toward or from the
shooting side. Wrong cycles Early's additions among living teammates,
leaving the shooter unchanged. Refit all, plus a fixed Wrong at test.
All aggregate event gates include a common shooter and rival context,
including projected shooter exposure, and max-pooled candidate features.

Fit any exchange with logistic regression and its first counterpart
given exchange with a masked choice. Multiply at scoring. Joint sums
squared errors over ten slots plus none. Shared fixes Early's gate.
Side scores any teammate credit. Named scores all individual teammate
probabilities plus their complement, retaining shooter and no exchange
as negatives. Conditional restricts to observed exchanges. Helper is
strictly conditional on a teammate exchanging first with no shooter tie
and at least two possible teammates. Renormalize the held choice over
teammates, never feeding this knowledge to an unconditional forecast.
Error means one minus top-slot credit. Direct fits a single competing
choice including no exchange. Hierarchy fits shooter vs teammate given
exchange separately then allocates teammate mass via Early's choice.

Price shooter death, rival death and shooter-side round victory by
integrating the forecasts against common training-only branch prices
using resources and candidate state. Resources fits the same pricing
model without any exchange or candidate terms. Unnamed sees the shooter/teammate
role but drops candidate-specific data. Raw fits outcomes directly from
Early's gate inputs. Single predicts any teammate credit directly.
Hindsight Oracle uses observed exchange credits for comparison only.

Strict excludes teams, event and map. Teams permits same map. Maps
excludes only map. First selects earliest eligible miss per round
before outcome filters. Positive Brier differences favor second model.
Resample whole series 10,000 times holding forecasts fixed, exploratory.
Calibration and alarms give predicted and observed credit. Name the
highest-probability teammate at first crossing per round. A tied correct
slot counts as a hit in alert counts. Median lead uses seconds at 64 Hz
on true alerts. Examples are selected after scoring.
"""

from pathlib import Path

import bustamitecue16 as f
import numpy as np
import pandas as pd
from bustamitecue16 import choice, development, e, g, m, p, position
from schefferitecue16 import poses
from schefferitestride16 import clouds_at
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import obscured

HORIZONS = (0, 8, 16, 24, 32, 48, 64)


def motion(b):
    x, past, rival, start = poses(b)
    delta = (x[:, :, :3] - past[:, :, :3]) / b["pose_lag"].clip(1)[:, None, None]
    delta[np.linalg.norm(delta, axis=2) > 5] = 0
    own = (np.arange(10)[None, :] == b["actor"][:, None])[:, :, None]
    ally = (x[:, :, 5] > 0) & ~rival & ~own[:, :, 0]
    at = (100 * b["r"][:, None] + np.arange(10)[None, :]) * 10**7 + b["t"][:, None]
    events = f.k.events()["dead"]
    ii = np.searchsorted(events, at, side="right") - 1
    ally &= ~((ii >= 0) & (at - events[ii.clip(0)] <= b["pose_age"][:, None]))
    assert not np.any(ally & (np.arange(10)[None, :] // 5 != b["actor"][:, None] // 5))
    detail = np.zeros((len(HORIZONS), len(x), 10, 10, 4), "f")
    smoke = clouds_at(b, start, 0)
    rays = np.zeros((len(HORIZONS), len(x), 10, 4), bool)
    projection = np.zeros((len(HORIZONS), len(x), 10, 2), dtype="f")
    view = position(x[:, None], 0)[1]
    for name, ix in b["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, u = np.where(rival[ix])
        r = ix[row]
        player = b["actor"][r]
        origin = x[ix, :, :3]
        eye0 = origin.copy()
        body0 = origin.copy()
        h = 64 - 18 * x[ix, :, 11]
        t = 45 - 14 * x[ix, :, 11]
        eye0[:, :, 2] += h
        body0[:, :, 2] += t
        rr, victim, friend = np.where(rival[ix, :, None] & (ally | own[:, :, 0])[ix, None, :])
        movers = ix[rr]
        for z, dt in enumerate(HORIZONS):
            elapsed = dt + b["pose_age"][ix, None, None] if dt else 0
            eyes = (origin + elapsed * delta[ix]).astype("f")
            bodies = eyes.copy()
            eyes[:, :, 2] += h
            bodies[:, :, 2] += t
            q, k = np.where(np.linalg.norm(eyes - eye0, axis=2) > 1)
            if len(q):
                valid = clear(scene, eye0[q, k], eyes[q, k]) & clear(scene, body0[q, k], bodies[q, k])
                a, c = q[~valid], k[~valid]
                eyes[a, c] = eye0[a, c]
                bodies[a, c] = body0[a, c]
            src = eyes[row, u]
            dst = bodies[row, player]
            vec = dst - src
            offset = np.stack([-vec[:, 1], vec[:, 0], np.zeros(len(r), "f")], axis=1)
            offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(1)
            for col, end in enumerate((dst, eyes[row, player], dst + offset, dst - offset)):
                rays[z, r, u, col] = clear(scene, src, end) & ~obscured(smoke, r, src, end)
            dist = np.linalg.norm(vec, axis=1).clip(1)
            angle = np.rad2deg(np.arccos(((vec * view[r, u]).sum(1) / dist).clip(-1, 1)))
            projection[z, r, u] = np.c_[np.exp(-angle / 6), np.exp(-dist / 700)]
            # directed ally and rival rays, static smoke
            for d, (i, j) in enumerate(((victim, friend), (friend, victim))):
                s0 = eyes[rr, i]
                e0 = bodies[rr, j]
                exposed = (clear(scene, s0, e0) | clear(scene, s0, eyes[rr, j])) & ~obscured(smoke, movers, s0, e0)
                vec = e0 - s0
                span = np.linalg.norm(vec, axis=1).clip(1)
                theta = np.rad2deg(np.arccos(((vec * view[movers, i]).sum(1) / span).clip(-1, 1)))
                pressure = np.exp(-theta / 6 - span / 700)
                detail[z, movers, victim, friend, d * 2] = exposed
                detail[z, movers, victim, friend, d * 2 + 1] = exposed * pressure
        del mesh, scene, tri
    return rays[1:], projection[1:], detail, ally, x, rival


def dataset(b):
    z, bear, detail, ally, x, rival = motion(b)
    ids = np.arange(len(x))
    live = z.any(3)
    threat = live * bear[:, :, :, 0] * bear[:, :, :, 1]
    priority = np.where(live.any(0), threat.max(0), -1).argmax(1)
    actor = b["actor"]
    take = ally.any(1) & live.any((0, 2))
    q = np.flatnonzero(take)
    clock = f.k.events()
    who = np.arange(10)[None, :]

    def first(s, t):
        return p.forward(clock, (b["r"][:, None] * 100 + s * 10 + t) * 10**7 + b["t"][:, None], "pair")

    given = first(priority[:, None], who)
    received = first(who, priority[:, None])
    roster = ally | (who == actor[:, None])
    elapsed = np.where(roster, np.minimum(given, received), 999)
    hit = elapsed.min(1) <= 64
    truth = (elapsed == elapsed.min(1, keepdims=True)) & hit[:, None]
    label = truth / truth.sum(1, keepdims=True).clip(1)
    selected = live[:, ids, priority]
    details = detail[:, ids, priority]
    initial = details[0]
    trace = details[1:]
    before = (np.maximum.accumulate(trace, axis=0) * selected[:, :, None, None]).max(0)
    near = (trace * selected[:, :, None, None]).max(0)

    reverse = (np.maximum.accumulate(trace[::-1], axis=0)[::-1] * selected[:, :, None, None]).max(0)
    pos, view = position(x[:, None], 0)
    v = pos[:, None] - pos[:, :, None]
    v[:, :, :, 2] -= 16
    dist = np.linalg.norm(v, axis=-1).clip(1)
    ang = np.degrees(np.arccos(((v * view[:, :, None]).sum(3) / dist).clip(-1, 1)))
    a = np.exp(-ang[ids, priority] / 6)
    b0 = np.exp(-ang[ids, :, priority] / 6)
    c = np.exp(-dist[ids, priority] / 700)

    def lag(key):
        ticks = clock[key]
        at = (100 * b["r"][:, None] + who) * 10**7 + b["t"][:, None]
        i = np.searchsorted(ticks, at, side="right") - 1
        return np.exp(-np.where(i >= 0, at - ticks[i.clip(0)], 999).clip(0, 999) / 12)

    raw = np.stack(
        (
            who == actor[:, None],
            a,
            b0,
            c,
            a * c,
            b0 * c,
            lag("shot"),
            lag("give"),
            lag("take"),
            x[:, :, 5] / 100,
            x[:, :, 7] / 4500,
        ),
        axis=2,
    )
    base = np.concatenate((raw, initial), axis=2)
    first_open = selected & (np.cumsum(selected, axis=0) == 1)
    early = (np.maximum.accumulate(trace, axis=0) * first_open[:, :, None, None]).max(0)
    perm = np.argsort(~ally, axis=1, kind="stable")
    rank = np.argsort(perm, axis=1)
    previous = perm[ids[:, None], (rank - 1) % ally.sum(1, keepdims=True).clip(1)]
    swap = np.where(ally, previous, who)

    assert not np.any(ally & (swap == who) & (ally.sum(1, keepdims=True) > 1))
    shifted = early[ids[:, None], swap]
    np.testing.assert_array_equal(shifted.max(1), early.max(1))

    def add(value):
        return np.concatenate((base, value), axis=2)

    all_forms = {
        "activity": raw,
        "static": base,
        "early": add(early),
        "through": add(before),
        "together": add(near),
        "later": add(reverse),
        "mirror": add((np.maximum.accumulate(trace[::-1], axis=0) * first_open[:, :, None, None]).max(0)),
        "full": add(trace.transpose(1, 2, 0, 3).reshape(len(x), 10, -1)),
        "rival": add(early[:, :, :2]),
        "friendly": add(early[:, :, 2:]),
        "wrong": add(shifted),
    }
    common = np.c_[
        b["forms"]["resources"],
        raw[ids, priority, 6:],
        raw[ids, actor],
        initial[ids, actor],
        details[1:, ids, actor].max(0),
        threat.max((0, 2)),
        selected.T,
    ]
    forms = {}
    for key, w in all_forms.items():
        z = np.c_[common, (w * roster[:, :, None]).max(1), (w * ally[:, :, None]).max(1)]
        forms[key] = (w[q], z[q])
    np.testing.assert_array_equal(forms["early"][1], forms["wrong"][1])
    rival_death = p.forward(clock, (100 * b["r"] + priority) * 10**7 + b["t"], "dead")
    nms = ally.sum(1)
    pure = hit & (label[ids, actor] == 0) & (nms >= 2)
    ties = truth.sum(1) > 1
    role = truth[ids, actor]
    print(
        "priority",
        len(q),
        "exchange",
        hit[q].sum(),
        "shooter",
        role[q].sum(),
        "ties",
        ties[q].sum(),
        "multi helper",
        pure[q].sum(),
        flush=True,
    )
    assert not np.any(label[~roster])
    bank = dict(
        ix=q,
        r=b["r"][q],
        t=b["t"][q],
        actor=actor[q],
        priority=priority[q],
        frame=b["frame"].iloc[q].reset_index(drop=True),
        hit=hit[q],
        truth=label[q],
        valid=roster[q],
        ally=ally[q],
        pure=pure[q],
        multi=nms[q] >= 2,
        ties=ties[q],
        lag=elapsed[q].min(1),
        given=given[q],
        received=received[q],
        delay=np.asarray(HORIZONS[1:])[selected[:, q].argmax(0)],
        opportunity=early[q],
        outcome=np.c_[b["y"][q, 3], rival_death[q] <= 64, b["y"][q, 4]],
        core=np.c_[b["forms"]["resources"], raw[ids, priority, 9:11]][q],
        candidate=np.concatenate((raw[:, :, 1:], initial), axis=2)[q],
    )
    return bank, forms


def prices(b, tr, te):
    y = b["outcome"]
    raw = b["core"]
    actor = b["actor"]
    credit = b["truth"]
    source = b["candidate"]
    role = np.stack((actor[:, None] == np.arange(10)[None, :], b["ally"]), 2) * 4.0
    x, st = m.transform(raw, tr)
    xx = st(raw[te])
    result = {"resources": m.expit(xx @ np.column_stack([m.logistic(x, v, penalty=80) for v in y[tr].T]))}
    for key, terms in (("unnamed", role), ("candidate", np.concatenate((role, source * 2.0), 2))):
        observed = (terms[tr] * credit[tr, :, None]).sum(1)
        coef = np.column_stack([m.logistic(np.c_[x, observed], v, penalty=80) for v in y[tr].T])
        none = xx @ coef[: x.shape[1]]
        contact = none[:, None, :] + terms[te] @ coef[x.shape[1] :]
        result[key] = m.expit(np.concatenate((none[:, None, :], contact), axis=1))
    return result


def normalize(v):
    den = v.sum(1, keepdims=True)
    assert np.all(den > 0)
    return v / den


def fit(b, forms, cv, wide):
    y = b["truth"]
    hit = b["hit"]
    valid = b["valid"]
    n = len(hit)
    ids = np.arange(n)
    actor = b["actor"]
    role = y[ids, actor]
    aggregate = b["outcome"]
    branch = np.zeros((n, 11, 3))
    anonymous = np.zeros_like(branch)
    resources = np.zeros_like(aggregate)
    raw = np.zeros_like(aggregate)
    single = np.zeros(n)
    c_actor = np.zeros(n)
    bank = {}

    def store(key, test, weights, gate):
        frozen = bank.setdefault(key, (np.zeros_like(y), np.zeros(n)))
        frozen[0][test] = weights
        frozen[1][test] = gate

    for tr, te in zip(*cv, strict=True):
        if not te.any():
            continue
        table = prices(b, tr, te)
        branch[te] = table["candidate"]
        anonymous[te] = table["unnamed"]
        resources[te] = table["resources"]
        train = tr & hit
        for key, (w, z) in forms.items():
            if not wide and key not in ("static", "early", "wrong", "through", "together", "later"):
                continue
            model = choice(w[train], y[train], valid[train], 10)
            weight = model(w[te], valid[te])
            x, st = m.transform(z, tr)
            xx = st(z[te])
            gate = m.expit(xx @ m.logistic(x, hit[tr], penalty=120))
            store(key, te, weight, gate)
            if key == "early":
                coef = np.column_stack([m.logistic(x, v, penalty=120) for v in aggregate[tr].T])
                raw[te] = m.expit(xx @ coef)
                single[te] = m.expit(xx @ m.logistic(x, hit[tr] - role[tr], penalty=120))
                a, std = m.transform(z, train)
                c_actor[te] = m.expit(std(z[te]) @ m.logistic(a, role[train], penalty=120))
                fixed = model(forms["wrong"][0][te], valid[te])
                store("fixed", te, fixed, gate)
                if wide:
                    direct = choice(w[tr], y[tr], valid[tr], 60, z[tr])
                    d = direct(w[te], valid[te], z[te])
                    store("direct", te, normalize(d), d.sum(1))
    weight, gate = bank["early"]
    hierarchical = normalize(weight * b["ally"]) * (1 - c_actor[:, None])
    hierarchical[ids, actor] = c_actor
    bank["hierarchy"] = (hierarchical, gate)
    joint = {}
    for key, (w, g0) in bank.items():
        assert np.isfinite(g0).all() and np.all((g0 > 0) & (g0 <= 1))
        assert not np.any(w[~valid])
        np.testing.assert_allclose(w.sum(1), 1)
        joint[key] = np.c_[1 - g0, g0[:, None] * w]
        np.testing.assert_allclose(joint[key].sum(1), 1)
    outcomes = {key: (v[:, :, None] * branch).sum(1) for key, v in joint.items()}
    outcomes["resources"] = resources
    outcomes["raw"] = raw
    outcomes["unnamed"] = (joint["early"][:, :, None] * anonymous).sum(1)
    outcomes["oracle"] = (np.c_[~hit, y][:, :, None] * branch).sum(1)
    return bank, joint, outcomes, single


def example(b, tag, i, who, static, early):
    row = b["frame"].iloc[i]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][i],
        "shooter",
        g.slot(b["actor"][i]),
        "threat",
        g.slot(b["priority"][i]),
        "teammate",
        g.slot(who[i]),
        "forecast",
        round(float(static[i, who[i]]), 5),
        round(float(early[i, who[i]]), 5),
        "first opening",
        b["delay"][i],
        "actual",
        [g.slot(v) for v in np.flatnonzero(b["truth"][i])],
        "first",
        b["lag"][i],
        "rival to teammate",
        b["given"][i, who[i]],
        "teammate to rival",
        b["received"][i, who[i]],
        "outcome",
        b["outcome"][i],
        flush=True,
    )


def alarms(rows, b, joint, key, prob):
    ids = np.arange(len(prob))
    who = prob.argmax(1)
    best = prob[ids, who]
    assert b["ally"][ids, who].all()
    credit = b["truth"][ids, who]
    for cut in (0.2, 0.4, 0.6):
        idx = e.first_crossing(b, best, cut)
        if not len(idx):
            continue
        ok = credit[idx] > 0
        miss = ~b["hit"][idx]
        shooter = ~ok & (b["truth"][idx, b["actor"][idx]] > 0)
        wrong = ~(miss | ok | shooter)
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="round",
                design=key,
                endpoint="teammate",
                n=len(idx),
                threshold=cut,
                one=best[idx].mean(),
                two=credit[idx].mean(),
                hits=ok.sum(),
                other=wrong.sum(),
                shooter=shooter.sum(),
                no_hit=miss.sum(),
                rounds=len(np.unique(b["r"])),
                median_s=np.median(b["lag"][idx[ok]]) / 64 if ok.any() else np.nan,
            )
        )
        if key == "early" and cut == 0.2:
            ref = joint["static"][:, 1:]
            for tag, sel in (("hit", ok), ("shooter", shooter), ("other", wrong), ("none", miss)):
                q = idx[sel]
                if not len(q):
                    continue
                i = q[np.argmax(best[q] - ref[q, who[q]])]
                example(b, tag, i, who, ref, prob)


def report(rows, b, split, bank, joint, outcome, single):
    y = b["truth"]
    hit = b["hit"]
    ids = np.arange(len(y))
    truth = np.c_[~hit, y]
    label = y * b["ally"]
    credit = label.sum(1)
    target = np.c_[1 - credit, label]
    opportunity = bank["early"][1]
    main = {}
    conditional = {}
    helper = {}
    binary = {"single": (single - credit)[:, None] ** 2}
    loss = {name: (p0 - b["outcome"]) ** 2 for name, p0 in outcome.items()}
    for name, (w, gate) in bank.items():
        v = joint[name]
        pr = v[:, 1:] * b["ally"]
        named = np.c_[1 - pr.sum(1), pr]
        shared = np.c_[1 - opportunity, opportunity[:, None] * w]
        side = normalize(w * b["ally"])
        winner = w.argmax(1)
        top = side.argmax(1)
        main[name] = np.c_[
            ((v - truth) ** 2).sum(1), ((named - target) ** 2).sum(1), ((shared - truth) ** 2).sum(1), (gate - hit) ** 2
        ]
        conditional[name] = np.c_[((w - y) ** 2).sum(1), 1 - y[ids, winner]]
        helper[name] = np.c_[((side - y) ** 2).sum(1), 1 - y[ids, top]]
        binary[name] = (pr.sum(1) - credit)[:, None] ** 2
        if split != "strict" or name not in ("static", "early", "through", "direct", "wrong", "hierarchy"):
            continue
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            ["contact", "side", "top_teammate", "actor_death", "rival_death", "win"],
            np.c_[gate, pr.sum(1), pr.max(1), outcome[name]],
            np.c_[hit, credit, y[ids, top], b["outcome"]],
        )
        for scope, idx in (("exchange", hit), ("teammate", b["pure"])):
            if scope == "exchange":
                forecast = w.max(1)
                observed = y[ids, winner]
            else:
                forecast = side.max(1)
                observed = y[ids, top]
            g.summarize(
                rows,
                b["frame"].iloc[idx],
                "calibration",
                split,
                scope,
                name,
                ["top"],
                forecast[idx, None],
                observed[idx, None],
            )
        alarms(rows, b, joint, name, pr)
    scopes = dict(all=ids, first=e.first(b, ids), multi=np.flatnonzero(b["multi"]))
    if split == "strict":
        scopes.update(
            early=np.flatnonzero(b["delay"] <= 16),
            late=np.flatnonzero(b["delay"] > 16),
            untied=np.flatnonzero(~b["ties"]),
        )
    for scope, idx in scopes.items():
        arms = [
            (name, "early")
            for name in ("static", "wrong", "through", "together", "later", "fixed", "hierarchy", "direct")
        ]
        if scope in ("all", "first"):
            arms += [(name, "early") for name in ("activity", "full", "mirror", "rival", "friendly")]
        p.score(rows, b, split, scope, idx, arms, main, ["joint", "named", "shared", "gate"], "all_clocks")
        p.score(rows, b, split, scope, idx[hit[idx]], arms, conditional, ["brier", "error"], "conditional")
        if scope != "multi":
            p.score(rows, b, split, scope, idx[b["pure"][idx]], arms, helper, ["brier", "error"], "helper")
        p.score(rows, b, split, scope, idx, arms + [("single", "early")], binary, ["side"], "side")
        p.score(
            rows,
            b,
            split,
            scope,
            idx,
            arms + [("resources", "early"), ("raw", "early"), ("unnamed", "early"), ("oracle", "early")],
            loss,
            ["actor_death", "rival_death", "win"],
            "consequence",
        )
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    scope=scope,
                    split=split,
                    design="observed",
                    endpoint="exchange",
                    n=len(idx),
                    hits=hit[idx].sum(),
                    teammate=credit[idx].sum(),
                    ties=b["ties"][idx].sum(),
                    pure=b["pure"][idx].sum(),
                    actor_death=b["outcome"][idx, 0].sum(),
                    rival_death=b["outcome"][idx, 1].sum(),
                    wins=b["outcome"][idx, 2].sum(),
                )
            )


def main():
    d = development()[0]
    all_clocks = p.sample(d)
    b, forms = dataset(all_clocks)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), all_clocks["r"]):
        # Match the original probe's fold construction before filtering.
        ix = b["ix"]
        np.testing.assert_array_equal(all_clocks["r"][ix], b["r"])
        bank = fit(b, forms, (cv[0][:, ix], cv[1][:, ix]), split == "strict")
        report(rows, b, split, *bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "roselitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
