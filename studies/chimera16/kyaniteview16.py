"""Kyanite. Can independent opening trajectories predict contact and cover?

Primary: before any team shot, compare prediction of the first friendly
participant in a clean exchange via common anonymous teammate inputs vs
adding a same-map clock-specific occupancy prior from other development
demos. Use Hematite no-screen clocks, >=1s clean lead and five-second
horizon, including failures. No current enemy coordinates or identities
are inputs. No observed damage, sight or trajectory after the pause from
this round is used in predictors. Historical priors require map exposure.

Clocks are 5v5 preplant with no friendly gun discharge since round
start and no estimated friendly viewport contact at the latest three
half-second samples. Contact requires a unique opposing first firearm
HP pair by five seconds and no global gunfire, opposing gun damage or
death in the first 63 ticks. Solo additionally requires no second
friendly shooter from pause until a second after contact or earlier
round end. Pair is remaining qualifying contact, not proof of support.
Early, ambiguous and absent contacts count as negatives. Interpreted
as offline development diagnostics only; no claims of actual hearing,
communication, reaction or causality.

Sample four donor formations by deterministic quantiles from each
eligible demo on the opposite side of the same map at the nearest
available game clock. Donors also passed the friendly opening filters.
Average equally by demo with zero features if none eligible. Training
rows omit donors from their own event or involving either team. All
donors in every fit also exclude both test teams and test event. The
Teams split holds those out. Transfer additionally excludes the test
map for supervised coefficients. Transfer still uses same-map historical
positions at prediction time: it is not an unseen-map experiment.

Use approximate eye-to-body static lines and horizontal headings; map
probes ignore smoke, flash, crouch and scope. Discount synthetic points
already in current friendly view when counting new lines. Project uses
constant-velocity extrapolation of the last half second for 0.75 s on
both sides, cancelling blocked moves. Reverse negates both movements.
Mixed removes clock matching. Static drops projected features. Reach
retains only proximity and approximate headings. Swap cycles assigned
features. Cue adds a personal interaction with anonymous step estimates.
Base is a conditional softmax on Track inputs including friendly movement,
gear, spacing, static map probes and possible gunfire and step reports.
Reference is Hematite Track ridge. Contact models use identical held
Hematite team probabilities. Solo models fix the Project participant
probabilities and vary estimated conditional teammate fire. Condition
on true identity only inside training, with Given and Rank diagnostics
also explicitly conditioning retrospectively.

Scores are summed Brier reductions including residual mass. Rank gives
top pick accuracy change among real contacts. First rows use earliest
threshold per side-round; gain observed minus forecast, time and lead
median seconds to impact and earliest activity among correct names.
Fixed compares accuracy on identical calls. Step requires a recent step,
Prior or Forecast >=.10 top probability from Reference or Project, Team
>=.20 event probability. Intervals bootstrap series at fixed scores.
Overlapping clocks, secondary contrasts exploratory. Printed slots
one-based, absent slot zero, absent time 999. Tick rate 64 Hz.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from hematiteview16 import cues, features, prepare
from history16 import OUT
from ilmeniteview16 import choose, errors, reference
from quinceview16 import heading
from rotateroute16 import bootstrap
from scipy.special import softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from varisciteview16 import logistic


def metadata(d, t):
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()[t["r"]]
    _, ix, b = np.unique(demos, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[t["r"][ix]]
    # Only include donor players' own eligible trajectories. To avoid
    # sample bias from opponent visibility, their enemy's actual state
    # need never be used when constructing a donor template.
    folds = list(partners(d, t["r"][ix], 0, "both", False))
    m = len(ix)
    permitted = np.zeros((m, m), bool)
    for fit, test in folds:
        permitted[test] = fit
    assert not permitted.diagonal().any()
    allowed = permitted & (arena[:, None] == arena[None])
    return ix, b, arena, folds, allowed


def trajectories(t, age, b, query, source, timing):
    # Exactly four donor formations per available demo. Ties rotated
    # by fixed quantiles, never optimized on contact. Repeat if sparse.
    group = b * 2 + t["side"]
    code = source * 2 + (1 - t["side"][query])
    buf = np.zeros((len(query), 4), int)
    quantiles = (0.5 + np.arange(4)) / 4
    for k, positions in pd.Series(code).groupby(code).indices.items():
        candidates = np.flatnonzero(group == k)
        assert len(candidates)
        for second, local in pd.Series(age[query[positions]]).groupby(age[query[positions]]).indices.items():
            near = candidates
            if timing:
                err = np.abs(age[candidates] - second)
                near = candidates[err == err.min()]
            buf[positions[local]] = near[(len(near) * quantiles).astype(int)]
    assert (t["side"][buf] != t["side"][query, None]).all()
    assert (b[buf] == source[:, None]).all()
    return buf


def probes(scene, t, h, donor, clock):
    # Pair five live listeners with twenty synthetic positions, not
    # the real opposition. Aggregate each donor demo separately.
    own = t["now"][h]
    fake = t["now"][donor].reshape(len(h), 20, -1)
    a = own[:, :, :3].copy()
    a[:, :, 2] += 62
    b = fake[:, :, :3].copy()
    b[:, :, 2] += 45
    face = heading(own[:, :, 3])
    aim = heading(fake[:, :, 3])

    def drift(now, past):
        delta = now[:, :, :3] - past[:, :, :3]
        delta[:, :, 2] = 0
        return delta * (np.minimum(1, 125 / np.linalg.norm(delta, axis=2).clip(1)) * 1.5)[:, :, None]

    move = drift(own, t["pos"][h, :, 12])
    move_other = drift(fake, t["pos"][donor, :, 12].reshape(len(h), 20, -1))

    def translate(x, step):
        shifted = x + step
        valid = clear(scene, x.reshape(-1, 3), shifted.reshape(-1, 3)).reshape(x.shape[:2])
        return np.where(valid[:, :, None], shifted, x)

    def scan(left, right):
        u, v = np.broadcast_arrays(left[:, :, None], right[:, None])
        visible = clear(scene, u.reshape(-1, 3), v.reshape(-1, 3)).reshape(u.shape[:-1])
        direction = v - u
        dist = np.linalg.norm(direction, axis=3)
        heading_now = (direction[:, :, :, :2] * face[:, :, None]).sum(3) / dist.clip(1)
        heading_other = (-direction[:, :, :, :2] * aim[:, None]).sum(3) / dist.clip(1)
        return np.exp(-dist / 700), visible, heading_now, heading_other

    near, line, point, opp = scan(a, b)
    self_view = line & (point > 0.60)
    incoming = line & (opp > 0.60)
    discount = ~self_view.any(1, keepdims=True)
    # Facing an already visible synthetic point conflicts with
    # no-contact observations, but a static ray cannot see smoke.
    fixed = [
        near.mean(2),
        near.max(2),
        (near * point).mean(2),
        (near * opp).mean(2),
        line.mean(2),
        self_view.mean(2),
        incoming.mean(2),
        (incoming & ~self_view).mean(2),
        (self_view & (self_view.sum(1, keepdims=True) >= 2)).mean(2),
        (discount * near * point).mean(2),
    ]

    def active(sign):
        approach, vision, facing, other = scan(translate(a, sign * move), translate(b, sign * move_other))
        gained = discount & vision
        sender = gained & (facing > 0.60)
        danger = gained & (other > 0.60)
        shared = sender.sum(1, keepdims=True) >= 2
        return [
            approach.mean(2),
            gained.mean(2),
            sender.mean(2),
            danger.mean(2),
            (sender & shared).mean(2),
            (sender & ~shared).mean(2),
            (danger & ~sender).mean(2),
        ]

    values = fixed + active(1)
    if clock:
        values += active(-1)
    # Scale bounded fractions for softmax. A 5% ray change is one
    # donor player; regularization reduces sensitivity to sparse rays.
    return np.stack(values, 2) * 5


def bank(d, t, b, arena, allowed):
    available = np.zeros((len(arena), 2), bool)
    available[b, t["side"]] = True
    h, src = np.where(allowed[b] & available[np.arange(len(arena))[None, :], (1 - t["side"])[:, None]])
    age = d.seconds.to_numpy()[t["r"]]
    same = trajectories(t, age, b, h, src, True)
    random = trajectories(t, age, b, h, src, False)
    data = np.empty((len(h), 5, 41), np.float32)
    for name, indices in pd.Series(arena[src]).groupby(arena[src]).indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(indices), 1024):
            k = indices[start : start + 1024]
            data[k, :, :24] = probes(scene, t, h[k], same[k], True)
            data[k, :, 24:] = probes(scene, t, h[k], random[k], False)
        del mesh, scene, tri
    assert np.isfinite(data).all()
    counts = np.bincount(h, minlength=len(b))
    print(
        "host-donor pairs",
        len(h),
        "available",
        (counts > 0).sum(),
        "same clock",
        (age[same[:, 0]] == age[h]).mean(),
        flush=True,
    )
    return h, src, data


def average(h, src, features, permitted, b):
    # Recompute summaries from permitted donors only, even for
    # training rows. Held-team and held-event donors never enter.
    keep = permitted[src]
    q = h[keep]
    ids, start, count = np.unique(q, return_index=True, return_counts=True)
    result = np.zeros((len(b), 5, features.shape[2]), np.float32)
    result[ids] = np.add.reduceat(features[keep], start, axis=0) / count[:, None, None]
    return result, np.bincount(q, minlength=len(b))


def forecasts(d, t, y, team):
    ix, b, arena, folds, allowed = metadata(d, t)
    h, src, blocks = bank(d, t, b, arena, allowed)
    n = len(b)
    t["donors"] = np.bincount(h, minlength=n)
    body = t["actor_inputs"]["track"]
    body = body - body.mean(1, keepdims=True)
    roles = dict(
        base=None,
        reach=slice(0, 4),
        static=slice(0, 10),
        project=slice(0, 17),
        reverse=np.r_[:10, 17:24],
        mixed=slice(24, 41),
        swap=slice(0, 17),
        cue=slice(0, 17),
    )
    plans = {"teams": folds}
    plans["transfer"] = [(tr & (arena != m), te & (arena == m)) for tr, te in folds for m in np.unique(arena[te])]
    prior = reference(t, y, team, b, plans)
    signals = t["heard_now"]
    event = y["contact"]
    target = t["actor"][:, None] == t["team"]
    group = team["current"]
    # State and motion from the five friends. No synthetic opponent
    # prior used for opening probability in the identity comparison.
    result = {}
    for split in plans:
        _, mass, original = prior[split]
        names = list(roles) if split == "teams" else ["base", "static", "project", "reverse", "mixed"]
        pred = {k: np.zeros((n, 5)) for k in names}
        auxiliary = {k: np.zeros((n, 5)) for k in ("direct", "line", "support", "reverse", "age")}
        seen = np.zeros(n, int)
        for tr, te in folds:
            # Every outer donor catalog excludes held participants
            # and event, including for the transfer sensitivity.
            raw, num = average(h, src, blocks, tr, b)
            assert np.array_equal(num[te[b]], t["donors"][te[b]])
            centered = raw - raw.mean(1, keepdims=True)
            for map_name in np.unique(arena[te]) if split == "transfer" else [None]:
                train = tr[b] & (arena[b] != map_name)
                test = te[b] & ((arena[b] == map_name) if map_name else True)
                seen[test] += 1
                mask = train & event
                inputs = mask | test
                reference_x = body[inputs]
                active = target[mask]
                for name in names:
                    design = reference_x
                    if name != "base":
                        z = centered[inputs][:, :, roles[name]].astype(float)
                        if name == "swap":
                            z = np.roll(z, 1, axis=1)
                        if name == "cue":
                            term = z * signals[inputs, :, None]
                            z = np.concatenate([z, term - term.mean(1, keepdims=True)], axis=2)
                        design = np.concatenate([design, z], axis=2)
                    w = choose(design[mask[inputs]], active, l2=30)
                    pred[name][test] = softmax(design[test[inputs]] @ w, axis=1)
                # Fit auxiliary outcomes at the actual actor only
                # in training. At inference integrate over all five.
                joint = train & event
                actor_rows = joint[:, None] & target
                obs = actor_rows.ravel()
                query = np.repeat(test, 5)
                # Conditional chance of no second firearm user given
                # a specific exchange participant.
                for name, index in dict(
                    direct=None, line=np.r_[4:10], support=np.r_[0:17], reverse=np.r_[:10, 17:24], age=np.r_[24:41]
                ).items():
                    if split == "transfer" and name not in ("direct", "support"):
                        continue
                    v = t["actor_inputs"]["body"][:, :, :18]
                    features = [np.broadcast_to(group[:, None, :7], (n, 5, 7)), v, signals[:, :, None]]
                    if index is not None:
                        features.append(raw[:, :, index])
                    x = np.concatenate(features, axis=2).reshape(n * 5, -1)
                    auxiliary[name][test] = logistic(x, obs, np.repeat(y["solo"], 5), query).reshape(-1, 5)
        assert (seen == 1).all()
        out = {k: p * mass[:, None] for k, p in pred.items()}
        out["reference"] = mass[:, None] * original
        for value in out.values():
            np.testing.assert_allclose(value.sum(1), mass)
        solo = {k: v * out["project"] for k, v in auxiliary.items() if v.any()}
        result[split] = (out, solo)
        print(split, "contact", event.sum(), "expected", mass.sum(), "covered", (t["donors"] > 0).sum(), flush=True)
    return result


def analyze(d, t, y, result, rows):
    r = t["r"]
    n = len(r)
    actor = t["actor"][:, None] == t["team"]
    event = y["contact"]
    first_hp = actor & event[:, None]
    alone = actor & y["solo"][:, None]
    arena = d["map"].to_numpy()[r]
    report = t["reported"]
    scopes = dict(
        all=np.ones(n, bool),
        coverage=t["donors"] > 0,
        unavailable=t["donors"] == 0,
        early=d.seconds.to_numpy()[r] <= 15,
        late=d.seconds.to_numpy()[r] > 15,
        report=report,
        silent=~report & ~t["busy"],
        T=t["side"] == 0,
        CT=t["side"] == 1,
    )
    for name in np.unique(arena):
        scopes["except_" + name] = arena != name
    for split, (out, solo) in result.items():
        for scope, mask in scopes.items():
            if split == "transfer" and scope not in ("all", "coverage", "report", "silent"):
                continue
            ci = bootstrap(d, r[mask])
            for task, p, truth, contrasts in [
                (
                    "contact",
                    out,
                    first_hp,
                    [
                        ("project", "base"),
                        ("project", "reference"),
                        ("project", "reverse"),
                        ("project", "mixed"),
                        ("project", "static"),
                        ("project", "swap"),
                        ("cue", "project"),
                        ("reach", "base"),
                        ("static", "reach"),
                    ],
                ),
                (
                    "solo",
                    solo,
                    alone,
                    [("support", "direct"), ("support", "line"), ("support", "age"), ("support", "reverse")],
                ),
                ("pair", {k: out["project"] - v for k, v in solo.items()}, first_hp & ~alone, [("support", "direct")]),
            ]:
                role = truth[mask]
                for model, ref in contrasts:
                    if model not in p or ref not in p:
                        continue
                    if scope != "all" and ref not in ("base", "direct", "mixed"):
                        continue
                    if scope.startswith("except_") and task != "contact":
                        continue
                    a = p[model][mask]
                    b = p[ref][mask]
                    ids = np.arange(len(a))
                    loss = errors(a, role)
                    hit = role[ids, a.argmax(1)]
                    other = role[ids, b.argmax(1)]
                    rows.append(
                        dict(
                            task=task,
                            scope=scope,
                            split=split,
                            n=mask.sum(),
                            events=role.sum(),
                            model=model,
                            ref=ref,
                            hits=hit.sum(),
                            old=other.sum(),
                            loss=loss.mean(),
                            **ci(errors(b, role) - loss),
                        )
                    )
                    if scope == "all" and task == "contact":
                        select = role.any(1)
                        rows.append(
                            dict(
                                task="rank",
                                scope=scope,
                                split=split,
                                n=select.sum(),
                                model=model,
                                ref=ref,
                                hits=hit.sum(),
                                old=other.sum(),
                                **bootstrap(d, r[mask][select])(hit[select].astype(float) - other[select]),
                            )
                        )
        # Diagnostic conditional chance of a second friendly player
        # firing given the retrospectively identified opener.
        ids = np.flatnonzero(event)
        j = t["actor"][ids] % 5
        mass = out["project"][ids, j]
        actual = y["solo"][ids]
        for name, p in solo.items():
            q = p[ids, j] / mass
            base = solo["direct"][ids, j] / mass
            rows.append(
                dict(
                    task="given",
                    split=split,
                    model=name,
                    ref="direct",
                    n=len(ids),
                    events=actual.sum(),
                    loss=np.square(q - actual).mean(),
                    estimate=q.mean(),
                    **bootstrap(d, r[ids])(np.square(base - actual) - np.square(q - actual)),
                )
            )
    out, solo = result["teams"]
    seq, tick = t["seq"], t["tick"]
    mass = out["project"].sum(1)
    full = np.arange(n)

    def show(task, model, p, truth):
        scores = p.max(1)
        pred = p.argmax(1)
        for cut in (0, 0.05, 0.08, 0.10, 0.15, 0.20):
            ids = first(seq, tick, scores, scores >= cut)
            if len(ids) < 10:
                continue
            hits = truth[ids, pred[ids]]
            ok = ids[hits]
            rows.append(
                dict(
                    task=task,
                    model=model,
                    cut=cut,
                    n=len(ids),
                    estimate=scores[ids].mean(),
                    precision=hits.mean(),
                    events=truth[ids].sum(),
                    hits=len(ok),
                    miss=len(ids) - len(ok),
                    lead=np.median(t["lead"][ok]) / 64 if len(ok) else np.nan,
                    time=np.median(t["lag"][ok]) / 64 if len(ok) else np.nan,
                    early=y["early"][ids].sum(),
                    solo=y["solo"][ok].sum(),
                    won=y["win"][ok].sum(),
                    **bootstrap(d, r[ids])(hits - scores[ids]),
                )
            )

    for name in ("project", "base", "reference", "mixed"):
        show("first", name, out[name], first_hp)
    show("first_solo", "support", solo["support"], alone)
    for tag, mask in dict(
        first=full >= 0,
        step=report,
        prior=out["reference"].max(1) >= 0.10,
        forecast=out["project"].max(1) >= 0.10,
        team=mass >= 0.2,
    ).items():
        ids = first(seq, tick, mass, mask)
        ci = bootstrap(d, r[ids])
        for ref in ("base", "reference", "mixed", "reverse"):
            choice = out["project"][ids].argmax(1)
            prior = out[ref][ids].argmax(1)
            hit = first_hp[ids, choice]
            old = first_hp[ids, prior]
            rows.append(
                dict(
                    task="fixed",
                    scope=tag,
                    model="project",
                    ref=ref,
                    n=len(ids),
                    events=event[ids].sum(),
                    hits=hit.sum(),
                    old=old.sum(),
                    miss=(~hit).sum(),
                    changed=(choice != prior).sum(),
                    gained=(hit & ~old).sum(),
                    lost=(~hit & old).sum(),
                    **ci(hit.astype(float) - old),
                )
            )
    score = out["project"].max(1)
    who = out["project"].argmax(1)
    baseline = out["base"].argmax(1)
    valid = first(seq, tick, score, score >= 0.05)
    success = first_hp[full, who]
    for reason, keep in dict(
        new=success & (who != baseline),
        loss=~success & first_hp[full, baseline],
        helped=success & y["live_answer"],
        early=y["early"],
        absent=~event & ~y["early"],
    ).items():
        test = valid[keep[valid]]
        if not len(test):
            continue
        k = test[score[test].argmax()]
        meta = d.iloc[r[k]]
        print(
            reason,
            arena[k],
            meta["round"],
            tick[k],
            "maps",
            t["donors"][k],
            "pick",
            t["team"][k, who[k]] + 1,
            "control",
            t["team"][k, baseline[k]] + 1,
            "p",
            round(score[k], 3),
            "reports",
            t["team"][k, t["heard_now"][k]] + 1,
            "actual",
            t["actor"][k] + 1,
            "first/impact/fall/ally/answer",
            *(t[key][k] for key in ("lead", "lag", "fall", "other", "reply")),
        )


def main():
    d, t, y = prepare()
    cues(d, t)
    team = features(d, t)
    predictions = forecasts(d, t, y, team)
    rows = []
    analyze(d, t, y, predictions, rows)
    pd.DataFrame(rows).to_csv(OUT / "kyaniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
