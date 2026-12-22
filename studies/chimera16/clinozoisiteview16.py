"""Clinozoisite: when does a potential helper cross an opening?

Development spectator forecasts at a teammate's preplant gun injury,
using every surviving friendly candidate other than the victim. Labels
as in Andalusite. Primary: one second until any personal discharge or
gun HP, then dealing gun HP first and living to injury +2s or earlier
round end. Early action counts as failure. Nobody is selected on later
presence or events. Positive gain is lower Brier except in first alerts
where it is observed minus expected frequency.

Compare Andalusite's independent nav projections with a synchronized
sweep, both players moving at current speed along collision-limited
head rays. A smoke center stays active until 22s after onset and a
positive flash_duration is treated as a proxy for total duration,
subtracting only observed consecutive matching history. Freeze uses
current utility indefinitely, bare ignores both. Motion controls hold
one side still and rotate whose predicted timing is attached.

The hazard model learns risk of first personal action in each quarter,
on those still quiet in training. At inference it integrates probabilities
at all requested delays without observing future action. This diagnostic
is distinct from true first useful support. Trading, round wins and
unobserved intentions cannot be inferred from a predicted opening.
All and quiet gains compare both to ref. Observed is descriptive
success minus the navigation baseline forecast in currently quiet
subgroups. First and drill gains are observed minus forecast.
Cross means at least one future probe opens with synchronous movement
and stays shut if the helper holds still. Late means no line for the
first three probes then some line. Neither uses actual future motion.
Changed means at least one updated ray or weighted angle among the
probes differs from frozen utility. Reverse reverses the ordering before
compression. Win scores repeat round outcome for each candidate.
Fixed predictions bootstrapped across series. Strict held event, map and
teams. Secondary analyses exploratory. Printed slots are one-based.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from andalusiteview16 import OUT, bootstrap, first, prepare, ridge, roll
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from zirconoliteview16 import align


def aged(d, t, u):
    f = d.iloc[t["r"][u]].reset_index(drop=True).assign(seconds=t["seconds"][u])
    smoke = clouds(f)
    ttl = np.zeros(smoke.shape[:2])
    for (series, demo), ix in f.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            a = z["start"]
        j, k = np.where(np.isfinite(smoke[ix, :, 0]))
        if len(j) == 0:
            continue
        p = smoke[ix[j], k].copy()
        p[:, 2] -= 60
        clock = t["tick"][u[ix[j]]]
        match = (np.abs(p[:, None] - a[None, :, 2:]).max(2) < 0.01) & (clock[:, None] >= a[None, :, 0])
        assert match.any(1).all()
        dt = clock - (match * a[None, :, 0]).max(1)
        assert ((dt >= 0) & (dt < 23 * 64)).all()
        ttl[ix[j], k] = 22 - dt / 64
    return smoke, ttl, f["map"].to_numpy()


def cast(scene, x, live, prev):
    # Head ray only. No claim that a player can physically walk this route.
    p = x[:, :, :3].copy()
    p[:, :, 2] += 64 - 18 * x[:, :, 11]
    delta = (x[:, :, :3] - prev[:, :, :3]) * 4
    delta[:, :, 2] = delta[:, :, 2].clip(-60, 60)
    speed = np.linalg.norm(delta, axis=2)
    delta *= np.minimum(1, 260 / speed.clip(1))[:, :, None]
    move = live & (speed > 1)
    hit = scene.run(
        np.ascontiguousarray(p[move], np.float32), np.ascontiguousarray(delta[move], np.float32), query="DISTANCE"
    )
    limit = np.zeros(move.shape)
    limit[move] = (hit - 12 / speed[move].clip(max=260)).clip(0, 2)
    return p, delta, limit


def sweep(d, t, a, i):
    u, link = np.unique(a, return_inverse=True)
    smoke, ttl, maps = aged(d, t, u)
    live = t["live"][u]
    x = t["x"][u, -1]
    prev = t["x"][u, 1]
    before = t["x"][u, 0]
    flash = x[:, :, 14]
    same = flash == prev[:, :, 14]
    left = (flash - 0.25 * same - 0.25 * (same & (before[:, :, 14] == flash))).clip(0)
    own = t["v"][u, None] // 5 == np.arange(10) // 5
    friends = live & own & (t["v"][u, None] != np.arange(10))
    peer = roll(friends)[link, i]
    shape = (len(u), 10, 8, 6)
    keys = ("both", "hold", "advance", "freeze", "bare", "past", "fixed_smoke", "fixed_flash", "instant_flash")
    out = {k: np.zeros(shape, "f") for k in keys}
    for name in np.unique(maps):
        m = np.flatnonzero(maps == name)
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        p, v, end = cast(scene, x[m], live[m], prev[m])
        _, old, stop = cast(scene, x[m], live[m], x[m] - prev[m] + before[m])
        rr, ii, jj = np.where(friends[m, :, None] & (live[m] & ~own[m])[:, None, :])
        r = m[rr]
        key = jj == t["k"][u[r]]
        shooter = x[r, ii].copy()
        rival = x[r, jj].copy()
        shooter[:, 14] = 0
        rival[:, 14] = 0

        for b in range(8):
            time = (b + 1) * 0.25
            new = p + v * np.minimum(end, time)[:, :, None]
            past = p + old * np.minimum(stop, time)[:, :, None]
            fog = np.where((ttl > time)[:, :, None], smoke, np.nan)
            # Compact active centers as obscured exits on an empty column.
            fog = np.take_along_axis(fog, np.argsort(~np.isfinite(fog[:, :, 0]), axis=1)[:, :, None], axis=1)
            for kind, start, dest in [("both", new, new), ("hold", p, new), ("advance", new, p), ("past", past, past)]:
                A = start[rr, ii].astype("f")
                B = dest[rr, jj].astype("f")
                wall = clear(scene, A, B)
                va = align(shooter, (B - A)[:, None])[:, 0]
                vb = align(rival, (A - B)[:, None])[:, 0]
                line0 = wall & ~obscured(fog, r, A, B)
                if kind == "both":
                    fixed = wall & ~obscured(smoke, r, A, B)
                for name2 in (
                    ("both", "freeze", "bare", "fixed_smoke", "fixed_flash", "instant_flash")
                    if kind == "both"
                    else (kind,)
                ):
                    line = fixed if name2 in ("freeze", "fixed_smoke") else wall if name2 == "bare" else line0
                    if name2 in ("bare", "instant_flash"):
                        face = va * line
                        enemy = vb * line
                    else:
                        reset = flash if name2 in ("freeze", "fixed_flash") else left - time
                        face = va * line * (reset[r, ii] <= 0)
                        enemy = vb * line * (reset[r, jj] <= 0)
                    buf = out[name2][:, :, b]
                    np.maximum.at(buf, (r, ii), np.c_[line, face, enemy, line & key, face * key, enemy * key])
        del mesh, scene, tri
    bank = {k: b[link, i] for k, b in out.items()}
    bank["peer"] = out["both"][link, peer]
    bank["reverse"] = bank["both"][:, ::-1]
    sel = bank["both"][:, :, 0] > 0
    hold = bank["hold"][:, :, 0] > 0
    flash_case = flash[link, i] > 0
    smoke_case = (bank["bare"][:, :, 0] > bank["both"][:, :, 0]).any(1)
    print(
        "utility",
        flash_case.sum(),
        smoke_case.sum(),
        "prior",
        np.any((bank["freeze"] != bank["both"]), axis=(1, 2)).sum(),
        flush=True,
    )
    return bank, dict(
        cross=(sel & ~hold).any(1),
        avoids=(~sel & hold).any(1),
        smoke=smoke_case,
        flash=flash_case,
        opens=sel.any(1),
        absent=~sel.any(1),
    )


def features(z):
    # Intervals 1-2, 3-4, 5-8, with first quarter also distinct.
    return np.c_[
        z[:, 0],
        z[:, 1],
        z[:, 2:4].mean(1),
        z[:, 4:].mean(1),
        z[:, :, 0].max(1),
        z[:, :, 1].max(1),
        z[:, :, 2].max(1),
        (z[:, :, 1] - z[:, :, 2]).max(1),
        (z[:, :, 2] - z[:, :, 1]).max(1),
    ]


def designs(base, bank):
    yield "nav", base
    for key in (
        "both",
        "hold",
        "advance",
        "past",
        "freeze",
        "bare",
        "peer",
        "reverse",
        "fixed_smoke",
        "fixed_flash",
        "instant_flash",
    ):
        yield key, np.c_[base, features(bank[key])]
    yield "contrast", np.c_[base, features(bank["both"]), features(bank["hold"]), features(bank["advance"])]


def models(x, y, action, h, g, folds, deep):
    silent = action >= h
    duel = y["deal"] | y["take"]
    live = y["hit_live"]
    joint = silent & live
    direct = ridge(x, np.c_[silent, joint, y["win"], live, duel & silent], g >= 0, g, folds, 65, True)
    touch = ridge(x, np.c_[duel, live], silent, g, folds, 65, True)
    direction = ridge(x, live[:, None].astype(float), silent & duel, g, folds, 100, True)
    if deep:
        parts = []
        # Exact silence is ticks 1..h-1. Preserve the inclusive lead boundary.
        cuts = [1] + list(range(16, h + 1, 16))
        for lo, hi in pairwise(cuts):
            parts.append(ridge(x, (action < hi)[:, None].astype(float), action >= lo, g, folds, 110, True))
    out = {}
    for name in folds:
        plain = direct[name].clip(0.0001, 0.999)
        p = touch[name].clip(0.001, 0.999)
        chance = direction[name][:, 0].clip(0.005, 0.995)
        forecast = dict(
            direct=plain[:, 1],
            time=plain[:, 0] * p[:, 1],
            contact=plain[:, 0] * p[:, 0] * chance,
            quiet=plain[:, 0],
            duel=plain[:, 0] * p[:, 0],
            win=plain[:, 2],
            generic=plain[:, 3],
        )
        if deep:
            gate = np.prod([1 - v[name][:, 0].clip(0.0001, 0.999) for v in parts], axis=0)
            forecast.update(hazard=gate * p[:, 0] * chance, hazard_quiet=gate)
        out[name] = forecast
    return out


def summaries(d, t, a, i, y, times, masks, action, h, split, out, conditions, rows):
    r = t["r"][a]
    tick = t["tick"][a]
    silent = action >= h
    truth = y["hit_live"] & silent
    quiet = masks["quiet"]
    target = dict(hit=truth, still=silent, duel=(y["deal"] | y["take"]) & silent, win=y["win"])
    for scope, mask in [("all", a >= 0), ("quiet", quiet)] + [(k, quiet & m) for k, m in conditions.items()]:
        if split != "strict" and scope not in ("all", "quiet"):
            continue
        ci = bootstrap(d, r[mask])
        for endpoint, kind in [("hit", "contact"), ("still", "quiet"), ("duel", "duel"), ("win", "win")]:
            if h == 32 and endpoint == "win":
                continue
            if scope not in ("all", "quiet") and endpoint != "hit":
                continue
            truth0 = target[endpoint][mask]
            p = out["both"][kind][mask]
            loss = (p - truth0) ** 2
            methods = [(name, kind) for name in out]
            if endpoint == "hit":
                methods += [("both", "direct"), ("both", "time"), ("both", "hazard"), ("nav", "hazard")]
            if endpoint == "still":
                methods += [("both", "hazard_quiet")]
            for name, ctrl in methods:
                if name == "both" and ctrl == kind:
                    continue
                if scope not in ("all", "quiet") and not (name in ("nav", "freeze", "bare", "hold") and ctrl == kind):
                    continue
                if scope == "quiet" and endpoint != "hit" and name not in ("nav", "both"):
                    continue
                q = out[name][ctrl][mask]
                base = (q - truth0) ** 2
                rows.append(
                    dict(
                        h=h,
                        split=split,
                        scope=scope,
                        target=endpoint,
                        ref=name + "_" + ctrl,
                        n=mask.sum(),
                        rate=truth0.mean(),
                        pred=p.mean(),
                        brier=loss.mean(),
                        base=base.mean(),
                        **ci(base - loss),
                    )
                )
    for name, kind in (("both", "contact"), ("both", "hazard"), ("nav", "contact"), ("contrast", "contact")):
        if split != "strict" and name != "both":
            continue
        q = out[name][kind]
        for cut in (0.10, 0.15, 0.20):
            ix = first(r, tick, q, quiet & (q >= cut))
            if len(ix) < 10:
                continue
            hit = truth[ix]
            yes = ix[hit]
            rec = dict(
                split=split,
                h=h,
                scope="first",
                ref=name + "_" + kind,
                target="hit",
                n=len(ix),
                hits=hit.sum(),
                cut=cut,
                pred=q[ix].mean(),
                rate=hit.mean(),
                early=(~silent[ix]).sum(),
                zero=(action[ix] > 128).sum(),
                lead=np.median(times["deal"][yes]) / 64 if len(yes) else np.nan,
                start=np.median(action[yes]) / 64 if len(yes) else np.nan,
                trade=y["trade"][yes].sum(),
                linked=y["linked"][yes].sum(),
                win=y["win"][yes].sum(),
                win_rate=y["win"][ix].mean(),
                **bootstrap(d, r[ix])(hit - q[ix]),
            )
            rows.append(rec)
            if split == "strict" and h == 64 and name == "both" and kind == "contact" and cut == 0.1:
                for case in (
                    hit & y["trade"][ix],
                    hit & conditions["flash"][ix],
                    ~hit & silent[ix],
                    ~hit & ~silent[ix],
                ):
                    if not case.any():
                        continue
                    choice = ix[case]
                    j = choice[q[choice].argmax()]
                    row = d.iloc[r[j]]
                    print(
                        "case",
                        row.pair,
                        row["map"],
                        row["round"],
                        tick[j],
                        i[j] + 1,
                        t["v"][a[j]] + 1,
                        t["k"][a[j]] + 1,
                        q[j],
                        action[j],
                        times["deal"][j],
                        times["take"][j],
                        times["success"][j],
                        y["trade"][j],
                        y["win"][j],
                        [k for k, z in conditions.items() if z[j]],
                        flush=True,
                    )

    if split == "strict":
        drills(d, r, tick, quiet, y, times, action, h, out, conditions, rows)
        for scope, mask in conditions.items():
            m = mask & quiet
            if m.sum() < 25:
                continue
            p = out["both"]["contact"]
            nav = out["nav"]["contact"]
            rows.append(
                dict(
                    split=split,
                    h=h,
                    scope="observed",
                    ref=scope,
                    n=m.sum(),
                    hits=truth[m].sum(),
                    rate=truth[m].mean(),
                    pred=p[m].mean(),
                    target="hit",
                    base_pred=nav[m].mean(),
                    early=(~silent[m]).sum(),
                    zero=(action[m] > 128).sum(),
                    trade=(truth[m] & y["trade"][m]).sum(),
                    win_rate=y["win"][m].mean(),
                    **bootstrap(d, r[m])(truth[m] - nav[m]),
                )
            )


def drills(d, r, tick, quiet, y, times, action, h, out, conditions, rows):
    # No future wall, flash, opponent identity or action filters.
    for key in ("changed", "fixed_flash", "fixed_smoke", "late", "near", "cross", "smoke"):
        m = quiet & conditions[key]
        ci = bootstrap(d, r[m])
        early = action < h
        p = 1 - out["both"]["quiet"]
        for ref in ("nav", "freeze", "instant_flash"):
            q = 1 - out[ref]["quiet"]
            err = (early[m] - p[m]) ** 2
            base = (early[m] - q[m]) ** 2
            rows.append(
                dict(
                    split="strict",
                    h=h,
                    scope="activation_" + key,
                    ref=ref,
                    n=m.sum(),
                    rate=early[m].mean(),
                    pred=p[m].mean(),
                    target="early",
                    base=base.mean(),
                    brier=err.mean(),
                    **ci(base - err),
                )
            )
        for kind, threshold in (("early", 0.5), ("duel", 0.20), ("hit", 0.10)):
            if kind == "early":
                prob = p
                label = early
            elif kind == "duel":
                prob = out["both"]["duel"]
                label = ~early & (y["take"] | y["deal"])
            else:
                prob = out["both"]["contact"]
                label = ~early & y["hit_live"]
            ix = first(r, tick, prob, m & (prob >= threshold))
            if len(ix) < 10:
                continue
            hit = label[ix]
            yes = ix[hit]
            rows.append(
                dict(
                    split="strict",
                    h=h,
                    scope="drill",
                    ref=key,
                    n=len(ix),
                    rate=hit.mean(),
                    pred=prob[ix].mean(),
                    target=kind,
                    cut=threshold,
                    hits=len(yes),
                    early=early[ix].sum(),
                    zero=(action[ix] > 128).sum(),
                    start=np.median(action[yes]) / 64 if len(yes) else np.nan,
                    win=y["win"][yes].sum(),
                    win_rate=y["win"][ix].mean(),
                    trade=y["trade"][yes].sum(),
                    **bootstrap(d, r[ix])(hit - prob[ix]),
                )
            )


def main():
    d, t, a, i, g, folds, y, times, masks, action, inputs = prepare()
    bank, conditions = sweep(d, t, a, i)
    for kind in ("fixed_smoke", "fixed_flash"):
        conditions[kind] = (bank[kind] != bank["both"]).any((1, 2))
    conditions["changed"] = (bank["freeze"] != bank["both"]).any((1, 2))
    conditions["near"] = bank["both"][:, :2, 0].any(1)
    conditions["late"] = (~bank["both"][:, :3, 0].any(1)) & bank["both"][:, 3:, 0].any(1)
    # Freeze the strongest Andalusite feature set, not its test predictions.
    base = next(x for key, x in inputs if key == "race")
    del inputs
    results = {h: {s: {} for s in folds} for h in [64, 32]}
    for key, x in designs(base, bank):
        use = folds if key in ("nav", "both", "contrast", "hold") else {"strict": folds["strict"]}
        for h in results:
            pred = models(x, y, action, h, g[a], use, key in ("nav", "both"))
            for s in use:
                results[h][s][key] = pred[s]
        print("fit", key, flush=True)
    rows = []
    for h, splits in results.items():
        for s, scores in splits.items():
            summaries(d, t, a, i, y, times, masks, action, h, s, scores, conditions, rows)
    pd.DataFrame(rows).to_csv(OUT / "clinozoisiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
