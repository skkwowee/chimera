"""Wulfenite. Who converts their next discharge after a nonfatal hit?

Spectator analysis on development only. Take Vanadinite's first hit
after 32 ticks without the shooter gun-damaging the same rival. Both
alive, no simultaneous rival discharge. Rival fired within eight ticks
or recently gun-damaged another friendly still alive. Require an exact
round/tick/shooter/rival match to the existing development wound pose
cache. This requires a preplant, unambiguous first opposing gun wound
after 64 ticks without one and at least a second after freeze. Overlapping
contests remain.

Read through the hit tick. For each of shooter S and rival R, look
only at their own next firearm discharge during the next 16 ticks.
A hit requires gun damage to that same opponent on the discharge tick.
A kill requires their gun death then. Score no such shot as zero.
Lead requires hitting before any successful opposing next discharge.
Keep simultaneous hits and neither as separate outcomes. The opponent
can be aiming elsewhere. Assess focal survival at +32 (or round end),
shooter survival and round win. All leads measured at 64 Hz.

Compare Vanadinite's cadence, damage, history and round features,
removing cumulative HP estimates. Add current exact range, equipment,
duck, movement, binary estimated screen behind map and smoke checks
and other friendly and opposing state. Health adds pose HP of both
players, thresholds and the rival's remaining HP relative to latest
damage. Aim uses yaw and pitch to the other player's torso and eye,
angle in units of a ten-unit target radius, and a few centering thresholds.
Full combines Health and Aim. Stale and prior controls apply headings
from -8 and -1 ticks to current positions, rotate offsets yaw by
eight degrees, flat uses horizontal centering, and wrong uses current
gaze toward a different nearest living opponent if available. Also
test each heading separately. After seeing the horizontal advantage,
refit Flat across teams and maps and compare with stale or rotated
yaw. Split adds separate vertical offsets above the eye and below the
torso to Flat to avoid weighting yaw and pitch equally. These are
spectator state, including
hidden players. Never use as player advice. Angles cannot recover
intent, exact recoil, hitboxes, actual perception or cause.

Fit direct logistic models and a staged forecast multiplying predicted
shot by conditional hit given shot, then conditional kill given hit.
For Flat, mix predicted next-shot lethal events from either participant
to predict survival and round win. Normalize probabilities if their sum
exceeds one. Fit the three scenarios with shared slopes and offsets.
Fit Split's staged discharge and accuracy model as a further check.
Stages fit on training subsets only. Separately assess conditional
accuracy on held shots as a selected diagnostic. No realized held
shot enters prospective forecasts. Main comparisons are Full against
Health for hits and Full against Aim for kills. Strict excludes both
teams, tournament and map. Teams permits map. Maps holds out only
map. Paired series bootstrap with fixed forecasts and 5000 draws.
Stage targets refer to that model's staged forecast against the
direct reference. Conditional accuracy and lethality compare both
conditional models. Both_fire uses held discharges as a retrospective
subset only. For the alerts Stage uses Flat. First qualifying call per
round, highest probability on ties. Lead
seconds on correct calls. Absolute replay ticks, one-based team slots.
Exploratory, no independent confirmation.
"""

import numpy as np
import pandas as pd
from pyromorphiteview16 import screen
from roseliteview16 import bearing, body, direction, eye, norm, wrap
from scipy.special import expit
from vanadiniteview16 import OUT, bootstrap, code, extract, first, folds, load, logits, pulse, read, scale, window

FILE = OUT / "wulfeniteview.csv"


def sample(rows, d, z):
    q, y, base = extract(d, z, rows)
    b = read()
    src = code(b["r"], b["tick"], b["i"], b["j"])
    key = code(q["r"], q["t"], q["j"], q["v"])
    order = np.argsort(src)
    assert np.all(np.diff(src[order]) > 0)
    keep = np.isin(key, src)
    u = order[src[order].searchsorted(key[keep])]
    np.testing.assert_array_equal(src[u], key[keep])
    q = {k: v[keep] for k, v in q.items()}
    r, t, j, v = [q[k] for k in ("r", "t", "j", "v")]
    cycle = pulse(q, base[keep])["cycle"]
    cycle = np.delete(cycle, [5, 6, 7, 9, 10, 11], axis=1)

    def pose(offset):
        (ix,) = np.flatnonzero(b["off"] == offset)
        return b["x"][u, ix].astype(float)

    x = pose(0)
    a = np.arange(len(r))
    assert ((x[a, j, 5] > 0) & (x[a, v, 5] > 0)).all()
    rows.append(
        dict(
            kind="selection",
            scope="paired",
            n=len(keep),
            retained=len(u),
            rounds=len(np.unique(r)),
            hp_diff=((base[keep, 6] != x[a, v, 5]) | (base[keep, 5] != x[a, j, 5])).sum(),
        )
    )
    outcomes = {k: y[k][keep] for k in ("safe", "shooter_safe", "win")}
    return q, outcomes, cycle, x, pose(-1), pose(-8)


def labels(q, z, y):
    r, t, j, v = [q[k] for k in ("r", "t", "j", "v")]
    a, e = window(z["raw"], r, t, 16)
    _, at, s, b, g, k, h = e.T
    for tag, src, dst, lag in (("s_", j, v, q["our"]), ("r_", v, j, q["rival"])):
        exact = (s == src[a]) & (b == dst[a]) & (at - t[a] == lag[a]) & (g == 1)
        shot = lag <= 16
        hit = np.bincount(a[exact & (k == 0) & (h > 0)], minlength=len(r)) > 0
        kill = np.bincount(a[exact & (k == 1)], minlength=len(r)) > 0
        assert (kill <= hit).all() and (hit <= shot).all()
        y[tag + "shot"] = shot
        y[tag + "hit"] = hit
        y[tag + "kill"] = kill
    st = np.where(y["s_hit"], q["our"], 999)
    rt = np.where(y["r_hit"], q["rival"], 999)
    y.update(slead=st < rt, rlead=rt < st, tie=(st == rt) & (st <= 16), neither=(st == rt) & (st > 16))
    assert np.all(sum(y[key].astype(int) for key in ("slead", "rlead", "tie", "neither")) == 1)


def features(d, z, q, cycle, x, prior, old):
    r, t, j, v = [q[k] for k in ("r", "t", "j", "v")]
    a = np.arange(len(r))
    src = np.r_[j, v]
    dst = np.r_[v, j]
    seen = screen(d, z, np.tile(r, 2), np.tile(t, 2), np.concatenate([x, x]), src, dst, dst)[np.arange(len(src)), dst]
    sa, ra = np.split(seen, 2)
    dist = norm(body(x[a, j]) - body(x[a, v]))

    def state(slot):
        here = x[a, slot]
        movement = norm(here[:, :3] - old[a, slot, :3])
        return np.c_[here[:, 6:15], movement, movement < 8, movement < 16]

    baseline = np.c_[cycle, state(j), state(v), sa, ra, sa & ra, dist, np.log1p(dist), dist < 500, dist < 1000]

    def health(slot):
        hp = x[a, slot, 5]
        return np.c_[hp, hp <= 20, hp <= 30, hp <= 40, hp <= 50]

    hp = np.c_[health(j), health(v), x[a, v, 5] <= q["hit_hp"]]

    def angle(src, dst, name):
        actor = x[a, src]
        avail = np.ones(len(r), bool)
        if name == "wrong":
            allowed = (
                (x[:, :, 5] > 0)
                & (np.arange(10)[None, :] // 5 != src[:, None] // 5)
                & (np.arange(10)[None, :] != dst[:, None])
            )
            ds = norm(x[:, :, :3] - actor[:, None, :3])
            dst = np.where(allowed, ds, np.inf).argmin(1)
            avail = allowed.any(1)
        target = x[a, dst]
        ray = body(target) - eye(actor)
        head = eye(target) - eye(actor)
        view = {"stale": old, "prior": prior, "yaw_old": old}.get(name, x)[a, src]
        yaw = view[:, 3] + (8 if name in ("rotate", "yaw_rotate") else 0)
        direct = direction(yaw, -view[:, 4])

        def gap(diff):
            if name in ("flat", "yaw_old", "yaw_rotate", "split"):
                return abs(wrap(bearing(diff) - yaw))
            return np.rad2deg(np.arccos(np.clip((direct * diff).sum(1) / norm(diff).clip(min=0.01), -1, 1)))

        torso, top = gap(ray), gap(head)
        error = np.minimum(torso, top)
        relative = error / np.rad2deg(np.arctan2(10, norm(ray))).clip(min=0.25)
        out = np.c_[
            np.log1p(error),
            error.clip(max=5),
            error <= 1,
            error <= 2,
            error <= 5,
            np.exp(-error / 2),
            np.exp(-top),
            relative.clip(max=4),
            relative < 1,
        ]
        if name == "split":

            def elevation(ray):
                return np.rad2deg(np.arctan2(ray[:, 2], norm(ray[:, :2])))

            above = (-view[:, 4] - elevation(head)).clip(0, 12)
            below = (elevation(ray) + view[:, 4]).clip(0, 12)
            out = np.c_[out, above, below, above > 1, below > 1, below > 3, below > 5, np.exp(-(above + below))]
        if name == "flat":
            q["syaw" if src is j else "ryaw"] = error
        if name == "full":
            q["sangle" if src is j else "rangle"] = error
        return out * avail[:, None]

    q.update(shp=x[a, j, 5], rhp=x[a, v, 5], both_seen=sa & ra)
    sh, rh = angle(j, v, "full"), angle(v, j, "full")
    health_base = np.c_[baseline, hp]
    models = dict(
        base=baseline,
        health=health_base,
        aim=np.c_[baseline, sh, rh],
        full=np.c_[health_base, sh, rh],
        shooter=np.c_[health_base, sh],
        rival=np.c_[health_base, rh],
    )
    for name in ("stale", "prior", "wrong", "rotate", "flat", "yaw_old", "yaw_rotate", "split"):
        models[name] = np.c_[health_base, angle(j, v, name), angle(v, j, name)]
    assert all(np.isfinite(value).all() for value in models.values())
    return models


def refit(models, truth, group, cv, strict):
    names = [key for key in truth if key not in ("tie", "neither")]
    y = np.column_stack([truth[key] for key in names]).astype(float)
    p = {}
    for name, features in models.items():
        if not strict and name not in ("base", "health", "aim", "full", "stale", "flat", "split"):
            continue
        p[name] = {key: np.full(len(y), np.nan) for key in names}
        if name in ("health", "aim", "full", "flat", "split"):
            p[name].update(
                {
                    tag + "_" + key: np.full(len(y), np.nan)
                    for tag in ("s", "r")
                    for key in ("accuracy", "lethality", "stage_hit", "stage_kill")
                }
            )
        if name == "flat":
            outcomes = ["safe", "shooter_safe", "win"]
            p[name].update({"stage_" + key: np.full(len(y), np.nan) for key in outcomes})
            assert not (truth["r_kill"] & truth["s_kill"]).any()
            state = truth["s_kill"].astype(int) + 2 * truth["r_kill"].astype(int)
            branch = np.eye(3) * 8
        for train, test in cv:
            tr, te = train[group], test[group]
            assert np.isnan(p[name]["win"][te]).all() and not (tr & te).any()
            left, right = scale(features, tr, te)
            outputs = expit(right @ logits(left, y[tr], steps=14))
            for key, prob in zip(names, outputs.T, strict=True):
                p[name][key][te] = prob
            if name not in ("health", "aim", "full", "flat", "split"):
                continue
            for tag in ("s_", "r_"):
                for event, target, key in (("shot", "hit", "accuracy"), ("hit", "kill", "lethality")):
                    mask = truth[tag + event]
                    beta = logits(left[mask[tr]], truth[tag + target][tr & mask, None].astype(float), steps=14)
                    p[name][tag + key][te] = expit(right @ beta)[:, 0]
            if name == "flat":

                def risk(tag, name=name, te=te):
                    return np.prod([p[name][tag + key][te] for key in ("shot", "accuracy", "lethality")], axis=0)

                shot, reply = risk("s_"), risk("r_")
                w = np.c_[(1 - shot - reply).clip(min=0), shot, reply]
                w /= w.sum(1, keepdims=True)
                beta = logits(
                    np.c_[left, branch[state[tr]]], y[tr][:, [names.index(key) for key in outcomes]], steps=14
                )
                scenarios = expit((right @ beta[:-3])[:, None, :] + 8 * beta[-3:][None, :, :])
                mixture = (w[:, :, None] * scenarios).sum(1)
                for key, prob in zip(outcomes, mixture.T, strict=True):
                    p[name]["stage_" + key][te] = prob
        if name in ("health", "aim", "full", "flat", "split"):
            for tag in ("s_", "r_"):
                p[name][tag + "stage_hit"] = p[name][tag + "shot"] * p[name][tag + "accuracy"]
                p[name][tag + "stage_kill"] = p[name][tag + "stage_hit"] * p[name][tag + "lethality"]
        assert all(np.isfinite(a).all() for a in p[name].values())
    return p


def groups(q, y):
    n = len(q["r"])
    each = np.ones(n, bool)
    earliest = first(q["r"], q["t"], np.zeros(n), each)
    return dict(
        all=each,
        first=np.isin(np.arange(n), earliest),
        support=q["support"],
        mutual=q["both_seen"],
        fresh=q["support"] & q["fresh"],
        both_fire=y["s_shot"] & y["r_shot"],
        shooter_close=q["sangle"] <= 1,
        rival_close=q["rangle"] <= 1,
        rival_far=q["rangle"] >= 5,
        low_rival=q["rhp"] <= 30,
        low_shooter=q["shp"] <= 30,
        valid=q["valid"],
        recent=q["recent"],
    )


def assess(rows, d, q, y, p, m, split):
    tests = [("full", name) for name in p if name != "full"] + [("health", "base"), ("aim", "base")]
    tests += [("flat", ref) for ref in ("base", "health", "yaw_old", "yaw_rotate") if ref in p] + [
        ("split", "flat"),
        ("split", "health"),
    ]

    def score(scope, mask, ci, key, model, ref, new, old):
        obs = y[key][mask]
        prob = p[model][new][mask]
        prev = p[ref][old][mask]
        loss = (prob - obs) ** 2
        base = (prev - obs) ** 2
        rows.append(
            dict(
                kind="score",
                scope=scope,
                split=split,
                model=model,
                ref=ref,
                target=new,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                observed=obs.mean(),
                pred=prob.mean(),
                score=loss.mean(),
                base=base.mean(),
                **ci(base - loss),
            )
        )

    for scope in ("all", "first", "support", "mutual", "fresh", "valid", "both_fire"):
        if split != "strict" and scope != "all":
            continue
        mask = m[scope]
        ci = bootstrap(d, q["r"][mask])
        for model, ref in tests:
            if scope != "all" and (model not in ("full", "flat") or ref not in ("health", "aim")):
                continue
            for key in y:
                if key not in p[model]:
                    continue
                if scope != "all" and key not in ("r_hit", "s_hit", "r_kill", "s_kill", "slead", "rlead", "win"):
                    continue
                score(scope, mask, ci, key, model, ref, key, key)
        for tag in ("s_", "r_"):
            for event in ("hit", "kill"):
                for model in ("full", "flat", "split"):
                    score(scope, mask, ci, tag + event, model, model, tag + "stage_" + event, tag + event)
                    if model in ("flat", "split"):
                        score(scope, mask, ci, tag + event, model, "health", tag + "stage_" + event, tag + event)
        for key in ("safe", "shooter_safe", "win"):
            score(scope, mask, ci, key, "flat", "flat", "stage_" + key, key)
    for tag in ("s_", "r_"):
        for event, key, stage in (("shot", "hit", "accuracy"), ("hit", "kill", "lethality")):
            mask = y[tag + event]
            ci = bootstrap(d, q["r"][mask])
            for ref in ("health", "aim"):
                for model in ("full", "flat"):
                    score(tag + event, mask, ci, tag + key, model, ref, tag + stage, tag + stage)
    for key in ("s_hit", "r_hit", "s_kill", "r_kill", "win"):
        print(
            split,
            key,
            {
                mod: round(((p[mod][key] - y[key]) ** 2).mean().item(), 6)
                for mod in ("base", "health", "aim", "stale", "full", "flat", "split")
            },
            flush=True,
        )


def alerts(rows, d, q, y, p):
    r, t = q["r"], q["t"]
    for tag, delay in (("s", q["our"]), ("r", q["rival"])):
        for key, cuts in (("_hit", (0.4, 0.5, 0.65)), ("_kill", (0.2, 0.3, 0.5)), ("lead", (0.4, 0.5))):
            name = tag + key
            for model in ("health", "full", "flat", "stage"):
                if model == "stage" and key == "lead":
                    continue
                prob = p[model][name] if model != "stage" else p["flat"][tag + "_stage" + key]
                for cut in cuts:
                    ix = first(r, t, prob, prob >= cut)
                    if not len(ix):
                        continue
                    hits = ix[y[name][ix]]
                    rows.append(
                        dict(
                            kind="call",
                            scope="all",
                            target=name,
                            model=model,
                            n=len(ix),
                            cut=cut,
                            hits=len(hits),
                            miss=len(ix) - len(hits),
                            pred=prob[ix].mean(),
                            observed=len(hits) / len(ix),
                            rounds=len(np.unique(r)),
                            lead=np.median(delay[hits]) / 64 if len(hits) else np.nan,
                        )
                    )
    for key in ("r_hit", "r_kill", "s_kill"):
        prob = p["flat"][key[:2] + "stage_" + key[2:]]
        ix = first(r, t, prob, q["support"] & (prob >= 0.2))
        for success in (True, False):
            choose = ix[y[key][ix] == success]
            if not len(choose):
                continue
            i = choose[prob[choose].argmax()]
            frame = d.iloc[r[i]]
            print(
                key,
                success,
                frame.pair,
                frame["map"],
                frame["round"],
                t[i],
                "CT" if q["j"][i] >= 5 else "T",
                "shooter",
                q["j"][i] % 5 + 1,
                "rival",
                q["v"][i] % 5 + 1,
                "focal",
                q["f"][i] % 5 + 1,
                "pred",
                round(prob[i].item(), 3),
                {k: round(q[k][i].item(), 3) for k in ("shp", "rhp", "syaw", "ryaw", "our", "rival", "die", "loss")},
                {k: int(y[k][i]) for k in ("s_hit", "s_kill", "r_hit", "r_kill", "safe", "win")},
                flush=True,
            )


def main():
    rows = []
    d, z = load()
    q, y, cycle, x, prior, old = sample(rows, d, z)
    labels(q, z, y)
    models = features(d, z, q, cycle, x, prior, old)
    m = groups(q, y)
    for scope, mask in m.items():
        rows.append(
            dict(
                kind="counts",
                scope=scope,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                **{key: value[mask].sum() for key, value in y.items()},
            )
        )
    print(rows[2], flush=True)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p = refit(models, y, group, cv, split == "strict")
        assess(rows, d, q, y, p, m, split)
        if split == "strict":
            alerts(rows, d, q, y, p)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
