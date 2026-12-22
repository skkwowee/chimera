"""Almandine. Handing off a shooting role one second after a kill.

Primary comparison: full refresh against frozen +32 inputs for the
three-way outcome none, previous shooter first, teammate first. Exactly
one distinct friendly gun discharger during ticks 1..32 following a gun
kill. At +64 require a continuing round with no other deaths and >=2
living teammates using Variscite's development sample. Compare the same
+64 risk set and same future period in every model. Frozen is a stale
information control at +64, never an evaluation of live +32 predictions.

Clean means no gunshot or opposing firearm HP in ticks 1..63 after the
pause and one unique first friendly gun discharger by tick 320. Early
events, absent shots and ties count as none. Quick instead requires first
friendly gun discharge in ticks 1..64 without a lead condition. Effective
asks that the clean first shooter deal gun damage to an opponent and not
die through one second from their shot or earlier round end. A handoff
does not imply coordinated fire, a shared target or intention to help.

Friendly telemetry, estimated screen, anonymous step and gun reports.
Xenotime/Sapphire proximity and ally masking assumptions, no enemy
identities, hidden positions or enemy actions as predictor inputs. The
radial sound threshold cannot establish audibility or perception. Screen
is possible sight with estimated walls, smoke, scope and flash limits.
These are team information assumptions for replay review.

Training-only logistic stages estimate wait, clean given wait, then the
first friendly role given clean. Role predictions are never conditioned on
actual future events at deployment. References to known clean cases are
retrospective diagnostics. Named predictions allocate handoff mass across other friendly players by
conditional softmax, penalty 10, fitted only on training handoffs. Named
role tests among actual handoffs with >=2 alternatives use the true outcome
solely to evaluate. Wrong cycles report inputs, wrong_view cycles screens.
Primary loss sums across three classes. Binary
diagnostics use single-probability Brier. Positive gains favor model vs
reference. Strict excludes both teams, event and map. Teams permits map.
Maps excludes map alone. Intervals resample series with predictions
fixed. Multiple secondary contrasts, two side perspectives and overlapping
horizons. First calls take earliest qualifying per round and side, gain is
observed minus predicted, median lead in seconds among hits, 64 ticks/s.
Win residuals use refreshed forecasts and are descriptive. Printed slots
one-based, zero missing, 999 absent tick.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from varisciteview16 import dataset, logistic, softmax
from zephyrview16 import gaze


def norm(z):
    return np.linalg.norm(z, axis=-1)


def prepare():
    d, t, bank, frames, y = dataset()
    g, i, n = y["group"], y["slots"], y["size"]
    a = y["pos"][g]
    start = n.cumsum() - n
    sync = t["history"][a, i]
    single = sync[:, 1, 4:].any(1)
    keep = np.add.reduceat(single.astype(int), start) == 1
    h = np.flatnonzero(keep)
    who = np.flatnonzero(single & keep[g])
    np.testing.assert_array_equal(g[who], h)
    assert np.array_equal(t["live"][y["pos"]].sum(1), n + y["enemy_size"])
    peer = start[g] + (np.arange(len(g)) + 1 - start[g]) % n[g]
    other = ~single

    def mean(x):
        return np.add.reduceat(x.astype(float), start, axis=0) / n[:, None]

    def roles(x):
        return np.c_[x[who], np.maximum.reduceat(np.where(other[:, None], x, -np.inf), start, axis=0)[h]]

    def shared(x):
        return np.c_[mean(x)[h], np.maximum.reduceat(x, start, axis=0)[h]]

    hist = bank[a, :, i]
    now = hist[:, 8]
    prev = hist[:, 4]
    lead = t["i"][a] == i

    def encode(k):
        up = hist[:, k]
        past = hist[:, k - 4]
        mid = hist[:, k - 2]
        move = up[:, :3] - past[:, :3]
        face = gaze(up)
        ready = (up[:, 8] > 0) & (up[:, 9] == 0) & (up[:, 14] <= 0)
        vis = frames[a, k // 4 - 1, i, :, 3].astype(bool) & (np.arange(10)[None, :] // 5 != i[:, None] // 5)
        state = np.c_[
            up[:, 5] / 100,
            (past[:, 5] - up[:, 5]) / 100,
            up[:, 7] / 5000,
            ready,
            up[:, 14] > 0,
            up[:, 10] > 0,
            sync[:, 0, 8 - k : 12 - k].any(1),
            norm(move) / 115,
            (move * face).sum(1) / 115,
            (norm(up[:, :3] - mid[:, :3]) - norm(mid[:, :3] - past[:, :3])) / 60,
            (gaze(past) * face).sum(1),
        ]
        shot = sync[:, 1, 8 - k : 12 - k]
        fire = np.c_[shot.any(1), shot[:, :2].any(1), np.minimum(shot.sum(1), 6) / 6]
        note = t["earlier"][a, i] if k == 4 else t["notes"][a, i, :, :4]

        def report(c):
            bins = note[:, c]
            return np.c_[bins.any((1, 2)), bins.any(2).sum(1) / 4, bins[:, :2].any((1, 2)), bins[:, :, 0].any(1)]

        return state, fire, np.c_[vis.any(1), vis.sum(1) > 1], report(0), report(1)

    p0, f0, v0, s0, b0 = encode(4)
    p, f, v, s, b = encode(8)
    np.testing.assert_array_equal(single, f0[:, 0] > 0)
    positions = {}

    def relation(k):
        # Project the prior shooter's line in open space. No ray queries
        # against hidden opponents. Only friendly faces and positions.
        ix = np.arange(len(g))
        ix[keep[g]] = who[keep.cumsum()[g[keep[g]]] - 1]
        pose = hist[:, k]
        face = gaze(pose)
        delta = pose[ix, :3] - pose[:, :3]
        dist = norm(delta)
        drift = pose[:, :3] - hist[:, k - 4, :3]
        toward = (drift * delta).sum(1) / np.maximum(dist, 1)
        close = np.exp(-dist / 600)
        target = delta + face[ix] * 800
        alignment = (target * face).sum(1) / np.maximum(norm(target), 1)
        projection = close * np.exp(5 * (alignment - 1))
        values = np.c_[
            close, close * toward / 115, projection, projection * (pose[:, 8] > 0), close * (face * face[ix]).sum(1)
        ]
        positions[k] = values
        return roles(values)[:, values.shape[1] :]

    fixed = np.c_[
        np.ones(len(h)),
        n[h] / 5,
        y["enemy_size"][h] / 5,
        y["side"][h],
        t["seconds"][y["pos"][h]] / 90,
        prev[who, 13],
        y["kill"][h] // 5 == y["side"][h],
        roles(np.c_[lead, p0, f0, v0, s0, b0]),
        relation(4),
    ]
    current = np.c_[fixed, roles(f)]
    body = np.c_[current, roles(p), relation(8)]
    view = np.c_[body, roles(v)]
    reports = np.c_[s, b]
    full = np.c_[view, roles(reports)]
    forms = dict(
        frozen=fixed,
        fire=current,
        body=body,
        view=view,
        steps=np.c_[view, roles(s)],
        guns=np.c_[view, roles(b)],
        full=full,
        stale=np.c_[view, roles(np.c_[s0, b0])],
        wrong=np.c_[view, roles(reports[peer])],
        wrong_view=np.c_[body, roles(v[peer]), roles(reports)],
        wrong_body=np.c_[current, roles(p[peer]), relation(4), roles(np.c_[v, reports])],
        shared=np.c_[fixed, shared(np.c_[f, p, v, reports]), relation(8)],
    )
    assert np.isfinite(full).all()
    z = {
        k: y[k][h]
        for k in [
            "r",
            "tick",
            "side",
            "wait",
            "clean",
            "actor",
            "win",
            "shoot",
            "hit_survived",
            "early",
            "size",
            "hit",
            "death",
        ]
    }
    z["old"] = i[who]
    z["other"] = (z["actor"] >= 0) & (z["actor"] != z["old"])
    z["quick"] = (z["actor"] >= 0) & (z["shoot"] <= 64)
    z["effective"] = z["clean"] & z["hit_survived"]

    def seen(m):
        return np.logical_or.reduceat(m, start)[h]

    z["quiet"] = ~seen(f[:, 0] > 0)
    z["none"] = z["quiet"] & ~seen(v[:, 0] | (b[:, 0] > 0))
    z["step"] = seen(s[:, 0] > 0)
    z["gun"] = seen(b[:, 0] > 0)
    z["on"] = seen(v[:, 0] > 0)
    z["solo"] = seen((f[:, 0] > 0) & other)
    z["brake"] = (norm(now[who, :2] - prev[who, :2]) < 25) & (norm(prev[who, :2] - hist[who, 0, :2]) > 45)
    print(
        "n,wait,clean,relay,quick,quiet,hidden",
        len(h),
        z["wait"].sum(),
        z["clean"].sum(),
        (z["clean"] & z["other"]).sum(),
        z["quick"].sum(),
        z["quiet"].sum(),
        z["none"].sum(),
        flush=True,
    )
    candidate = keep[g] & other
    gid = np.cumsum(keep)[g[candidate]] - 1
    np.testing.assert_array_equal(np.bincount(gid), z["size"] - 1)
    slot = i[candidate]
    size = np.bincount(gid)
    start = size.cumsum() - size
    shift = start[gid] + (np.arange(len(gid)) - start[gid] + 1) % size[gid]
    initial = np.c_[lead, p0, f0, v0, s0, b0, positions[4]][candidate]
    pose = np.c_[initial, f[candidate], p[candidate], positions[8][candidate]]
    sight = np.c_[pose, v[candidate]]
    context = reports[candidate]
    z["candidates"] = (
        gid,
        slot,
        dict(
            frozen=initial,
            body=pose,
            view=sight,
            full=np.c_[sight, context],
            wrong=np.c_[sight, context[shift]],
            wrong_view=np.c_[pose, v[candidate][shift], context],
        ),
    )
    return d, z, forms


def models(d, z, forms):
    r = z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    clean = z["clean"]
    wait = z["wait"]
    quick = z["quick"]
    allrows = r >= 0
    targets = [
        (allrows, wait),
        (wait, clean),
        (clean, z["other"]),
        (allrows, quick),
        (quick, z["other"]),
        (clean, z["hit_survived"]),
        (allrows, z["win"]),
    ]
    for split, lst in folds.items():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
        chosen = (
            forms
            if split == "strict"
            else {k: forms[k] for k in ("frozen", "fire", "body", "view", "full", "wrong", "wrong_view", "shared")}
        )
        stage = {key: np.zeros((7, len(r))) for key in chosen}
        direct = np.zeros((3, len(r)))
        gid, slot, design = z["candidates"]
        named = {k: np.zeros(len(slot)) for k in design}
        right = slot == z["actor"][gid]
        for train, test in lst:
            tr, te = train[b], test[b]
            for key, x in design.items():
                coef = softmax(x, gid, right, (tr & clean & z["other"])[gid])
                named[key][te[gid]] = x[te[gid]] @ coef
            for key, x in chosen.items():
                for a, (use, target) in enumerate(targets):
                    stage[key][a, te] = logistic(x, tr & use, target, te)
            for a, target in enumerate((clean, clean & z["other"], z["effective"])):
                direct[a, te] = logistic(forms["full"], tr, target, te)

        def joint(w, c, o, q, u, e, v):
            event = w * c
            return dict(
                clean=np.c_[1 - event, event * (1 - o), event * o],
                relay=event * o,
                quick=np.c_[1 - q, q * (1 - u), q * u],
                early=q * u,
                effective=event * e,
                win=v,
                wait=w,
                role=o,
                convert=e,
                source=u,
            )

        result = {key: joint(*value) for key, value in stage.items()}
        for key, columns in (("wait_only", [0]), ("cont_only", [1]), ("role_only", [2, 4]), ("hazard_only", [0, 1, 3])):
            adjusted = stage["frozen"].copy()
            adjusted[columns] = stage["full"][columns]
            result[key] = joint(*adjusted)
        event = direct[0]
        hand = np.minimum(event, direct[1])
        result["direct"] = dict(clean=np.c_[1 - event, event - hand, hand], relay=hand, effective=direct[2])
        print("fitted", split, flush=True)
        for key, x in named.items():
            odds = np.exp(x.clip(-20, 20))
            named[key] = odds / np.bincount(gid, odds)[gid]
        yield split, result, named


def evaluate(d, z, split, result, named, rows):
    r = z["r"]
    other = z["other"]
    clean = z["clean"]
    quick = z["quick"]
    truth = dict(
        clean=np.eye(3)[clean.astype(int) * (1 + other)],
        quick=np.eye(3)[quick.astype(int) * (1 + other)],
        relay=clean & other,
        early=quick & other,
        effective=z["effective"],
        win=z["win"],
        wait=z["wait"],
        role=other,
        convert=z["hit_survived"],
        source=other,
    )
    for task, target in truth.items():
        prediction = {key: v[task] for key, v in result.items() if task in v}
        if target.ndim == 2:
            loss = {k: np.square(p - target).sum(1) for k, p in prediction.items()}
            score = {k: p[:, 2] for k, p in prediction.items()}
            target = target[:, 2]
        else:
            loss = {k: np.square(p - target) for k, p in prediction.items()}
            score = prediction
        valid = dict(role=clean, convert=clean, source=quick).get(task, r >= 0)
        scopes = dict(all=valid)
        if split == "strict" and task in ("clean", "quick", "relay", "win", "role"):
            scopes.update(
                quiet=valid & z["quiet"],
                blind=valid & z["none"],
                stepping=valid & z["none"] & z["step"],
                braking=valid & z["brake"],
                other_fired=valid & z["solo"],
                continuing=valid & ~z["quiet"] & ~z["solo"],
            )
        for scope, mask in scopes.items():
            if mask.sum() < 25:
                continue
            ci = bootstrap(d, r[mask])
            for model, p in score.items():
                if scope != "all" and model not in ("full", "fire", "body", "view", "frozen"):
                    continue
                ref = dict(
                    fire="frozen",
                    body="fire",
                    view="body",
                    steps="view",
                    guns="view",
                    wrong="full",
                    wrong_view="full",
                    wrong_body="full",
                    shared="full",
                    stale="full",
                    direct="full",
                ).get(model, "frozen")
                rows.append(
                    dict(
                        split=split,
                        test="loss",
                        task=task,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        hits=target[mask].sum(),
                        obs=target[mask].mean(),
                        pred=p[mask].mean(),
                        loss=loss[model][mask].mean(),
                        **ci((loss[ref] - loss[model])[mask]),
                    )
                )
            for ref in ("fire", "body", "view", "shared", "hazard_only"):
                if scope != "all" and ref != "view":
                    continue
                rows.append(
                    dict(
                        split=split,
                        test="paired",
                        task=task,
                        scope=scope,
                        model="full",
                        ref=ref,
                        n=mask.sum(),
                        **ci((loss[ref] - loss["full"])[mask]),
                    )
                )
    first_calls(d, z, split, result, rows)
    names(d, z, split, result, named, rows)
    if split != "strict":
        return
    for kind, use in dict(clean=clean, rapid=quick).items():
        for label, group in dict(same=~other, relay=other).items():
            for scope, keep in dict(all=r >= 0, effective=z["hit_survived"], failed=~z["hit_survived"]).items():
                mask = use & group & keep
                win = result["full"]["win"][mask]
                rows.append(
                    dict(
                        split=split,
                        test="after",
                        task=kind,
                        scope=scope,
                        model=label,
                        n=mask.sum(),
                        hits=z["win"][mask].sum(),
                        pred=win.mean(),
                        obs=z["win"][mask].mean(),
                        effective=z["hit_survived"][mask].sum(),
                        **bootstrap(d, r[mask])(z["win"][mask] - win),
                    )
                )


def first_calls(d, z, split, result, rows):
    r = z["r"]
    team = 2 * r + z["side"]
    truth = z["clean"] & z["other"]
    for model in ["frozen", "full", "direct"]:
        value = result[model]["relay"]
        scopes = dict(all=r >= 0)
        if split == "strict" and model == "full":
            scopes.update(
                quiet=z["quiet"],
                blind=z["none"],
                steps=z["none"] & z["step"],
                rising=value >= 0.05 + result["frozen"]["relay"],
            )
        for scope, mask in scopes.items():
            for cut in (0.10, 0.15, 0.20, 0.25, 0.30):
                ids = first(team, z["tick"], value, mask & (value >= cut))
                if len(ids) < 20:
                    continue
                ok = truth[ids]
                good = ids[ok]
                rows.append(
                    dict(
                        split=split,
                        test="first",
                        task="relay",
                        model=model,
                        scope=scope,
                        cut=cut,
                        n=len(ids),
                        available=len(np.unique(team[mask])),
                        possible=len(np.unique(team[mask & truth])),
                        early=(~z["wait"][ids]).sum(),
                        same=(z["clean"][ids] & ~z["other"][ids]).sum(),
                        hits=len(good),
                        miss=len(ids) - len(good),
                        pred=value[ids].mean(),
                        obs=ok.mean(),
                        lead=np.median(z["shoot"][good]) / 64 if len(good) else None,
                        global_lead=np.median(z["early"][good]) / 64 if len(good) else None,
                        effective=z["hit_survived"][good].sum(),
                        wins=z["win"][good].sum(),
                        **bootstrap(d, r[ids])(ok - value[ids]),
                    )
                )
                if (split, model, scope, cut) == ("strict", "full", "all", 0.10):
                    for choose in (good[z["hit_survived"][good]], ids[~ok]):
                        for j in choose[np.argsort(-value[choose])[:3]]:
                            meta = d.iloc[r[j]]
                            print(
                                "example",
                                meta["map"],
                                meta["round"],
                                r[j],
                                z["tick"][j],
                                z["side"][j],
                                "p",
                                result["frozen"]["relay"][j],
                                value[j],
                                "previous,next",
                                z["old"][j] + 1,
                                z["actor"][j] + 1,
                                "quiet,screen,step,gun",
                                z["quiet"][j],
                                z["on"][j],
                                z["step"][j],
                                z["gun"][j],
                                "any,friendly,hp,death,win",
                                z["early"][j],
                                z["shoot"][j],
                                z["hit"][j],
                                z["death"][j],
                                z["win"][j],
                            )


def names(d, z, split, result, named, rows):
    gid, slot, _ = z["candidates"]
    r = z["r"]
    eligible = z["size"] >= 3
    truth = z["clean"] & z["other"]
    selected = eligible & truth
    y = np.zeros((len(r), 5))
    y[gid, slot % 5] = truth[gid] & (slot == z["actor"][gid])
    assert np.array_equal(y.sum(1), truth)
    for task, mask in (("choice", selected), ("fixed_rate", eligible), ("joint", eligible)):
        ci = bootstrap(d, r[mask])
        loss = {}
        for key, weight in named.items():
            prob = np.zeros_like(y)
            prob[gid, slot % 5] = weight
            np.testing.assert_allclose(prob.sum(1), 1)
            q = result["full" if task == "fixed_rate" else key]["relay"] if task != "choice" else np.ones(len(r))
            pred = q[:, None] * prob
            loss[key] = np.square(pred - y).sum(1) + np.square(q - truth)
            actor = prob.argmax(1) + 5 * z["side"]
            correct = truth & (z["actor"] == actor)
            ref = dict(full="frozen", view="body", wrong="full", wrong_view="full").get(key, "frozen")
            rows.append(
                dict(
                    split=split,
                    test="named",
                    task=task,
                    scope="multiple",
                    model=key,
                    ref=ref,
                    n=mask.sum(),
                    hits=correct[mask].sum(),
                    obs=correct[mask].mean(),
                    pred=pred.max(1)[mask].mean(),
                    loss=loss[key][mask].mean(),
                    **ci((loss[ref] - loss[key])[mask]),
                )
            )
            if task != "joint" or key != "full":
                continue
            value = pred.max(1)
            team = r * 2 + z["side"]
            for cut in (0.10, 0.15, 0.20):
                ids = first(team, z["tick"], value, eligible & (value >= cut))
                if len(ids) < 15:
                    continue
                ok = correct[ids]
                good = ids[ok]
                rows.append(
                    dict(
                        split=split,
                        test="first",
                        task="named",
                        scope="multiple",
                        model=key,
                        n=len(ids),
                        cut=cut,
                        available=len(np.unique(team[mask])),
                        possible=len(np.unique(team[selected])),
                        hits=len(good),
                        miss=len(ids) - len(good),
                        pred=value[ids].mean(),
                        obs=ok.mean(),
                        lead=np.median(z["shoot"][good]) / 64 if len(good) else None,
                        global_lead=np.median(z["early"][good]) / 64 if len(good) else None,
                        effective=z["hit_survived"][good].sum(),
                        wins=z["win"][good].sum(),
                        **bootstrap(d, r[ids])(ok - value[ids]),
                    )
                )
        rows.append(
            dict(
                split=split,
                test="paired",
                task=task,
                scope="multiple",
                model="full",
                ref="view",
                n=mask.sum(),
                **ci((loss["view"] - loss["full"])[mask]),
            )
        )


if __name__ == "__main__":
    data, labels, features = prepare()
    records = []
    for fold, predictions, shares in models(data, labels, features):
        evaluate(data, labels, fold, predictions, shares, records)
    pd.DataFrame(records).to_csv(OUT / "almandineview.csv", index=False, float_format="%.8f")
