"""Euclase. Do sightless turn and sound cues signal advantage or just contact?

Development only. Freeze on Monazite's quiet nonkiller clocks 0.5s after
opposing gun kills. No own gunfire or opposing gun damage exchanges during
those 32 ticks. Both sides have survivors, listener has a teammate, no
estimated personal screen at kill or freeze. Use Monazite's anonymous
step and gun sectors and friendly telemetry. Never use a future actor's
identity or unseen location as a feature. Overlapping clocks retained.

Primary target: deal first unambiguous gun HP in 1..96 ticks and remain
alive through that horizon or earlier round end. Primary forecast factors
exchange risk and conditional success, compared on ALL clocks for own
heading x personal reports versus identical main effects. Tied actors,
tied outcomes and missing contact are negatives. For an explicit sign
test fix the same predicted encounter mass across models. Evaluate
conditional scores only as secondary diagnostics of where gains arise.

Align adds the sector agreement to Combine. Focus adds turn and cue
agreement to Stance, controlling the position of any fallen ally as of
16 ticks before the initial kill. Coordinated adds the nearest ally's
orientation toward a fixed hypothetical 600u sector point. Lag_peer
holds this ally at the initial pose. Flipped rotates their heading 90
degrees. No inference about intentional play or subjective perception.

Trade = listener personally kills the teammate's original killer within
those 96 ticks after an exchange, with forecast cohort fixed to the side
that lost a player. Support = another ally deals damage to the same
opponent strictly after the listener's first exchange by the horizon.
No requirement that this actor was the proxy sound emitter.
Live_path restricts to casualty-side players with a surviving publicly
identified original killer. Impact is any exchange. Who is first exchange
with that killer given an exchange. Close is a surviving return kill given
that matchup. Chain multiplies these estimates. Lock_mass fixes the first
stage, lock_both the first two, lock_sign fixes first and last. Single
fits joint success directly. No overlapping-clock deduplication except
first qualifying per-round calls, ties by probability then row position. These are
outcomes, not features. Strict excludes both teams, tournament and map.
Positive gains lower Brier except calibration gives observed minus mean
probability. Intervals resample series with held forecasts fixed.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load
from exactbridge16 import partners
from history16 import OUT
from monaziteview16 import features, sample, wrap
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def outcomes(t, y):
    e = np.load(OUT / "popfire-local.npz")["events"]
    r = t["r"]
    lo, hi = np.searchsorted(e[:, 0], [r, r + 1])
    n = len(r)
    deal = y["role"] == 1
    live = ~y["death"]
    encounter = y["role"] >= 0
    support, trade, eliminate, pair = np.zeros((4, n), bool)
    for j in np.flatnonzero(encounter):
        _, tick, s, v, gun, kind, dmg = e[lo[j] : hi[j]].T
        dt = tick - t["tick"][j]
        i = t["i"][j]
        who = y["who"][j]
        lag = y["lag"][j]
        hp = (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (gun == 1)
        kill = hp & (kind == 1)
        allies = (s // 5 == i // 5) & (s != i)
        cover = allies & (v == who) & hp & (kind == 0) & (dmg > 0) & (dt > lag) & (dt <= 96)
        support[j] = cover.any()
        pair[j] = (cover & (s == t["peer"][j])).any()
        eliminate[j] = (kill & (s // 5 == i // 5) & (v == who) & (dt >= lag) & (dt <= 96)).any()
        if not t["same"][j]:
            actor = np.unique(s[kill & (dt == -32)])
            if len(actor) == 1:
                trade[j] = (kill & (s == i) & (v == actor[0]) & (dt >= lag) & (dt <= 96)).any()
    # Original opposing killer still alive is public from the kill feed.
    # No slot identity enters any design matrix.
    deaths = e[(e[:, 4] == 1) & (e[:, 5] == 1) & (e[:, 2] >= 0) & (e[:, 3] >= 0) & (e[:, 2] // 5 != e[:, 3] // 5)]
    feed = {}
    for row, tick, s, *_ in deaths:
        feed.setdefault((row, tick), set()).add(s)
    actor = np.array(
        [
            next(iter(feed[(row, stamp - 32)])) if len(feed[(row, stamp - 32)]) == 1 else -1
            for row, stamp in zip(r, t["tick"], strict=True)
        ]
    )
    t["eligible"] = (~t["same"]) & (actor >= 0) & t["live"][np.arange(n), actor]
    y["link"] = t["eligible"] & encounter & (actor == y["who"])
    return dict(
        safe=deal & live,
        deal=deal,
        late=deal & live & (y["lag"] >= 64),
        hot=deal & live & (y["lag"] >= 32),
        loss=encounter & ~live,
        trade=trade,
        trade_live=trade & live,
        support=support,
        partner=pair,
        eliminate=eliminate & live,
    )


def design(t):
    x = features(t)
    keys = ("heading", "combine", "align", "placebo", "state", "held", "change", "latechange", "stale")
    result = {name: x[name] for name in keys}
    # Directional probabilities need not depend on left vs right. Represent
    # stance toward anonymous reports by continuous agreement, averaged
    # over concurrent sectors. Compare past aim to updated aim. A cue
    # point is a fixed 600u along the reported quadrant, not enemy XYZ.
    own = t["own"]
    ally = t["friend"]
    bearings = t["own_signal"]
    angle = own[:, 1, 3, None] + 90 * np.arange(4)
    phase = np.deg2rad(angle)
    point = own[:, 1, None, :2] + 600 * np.stack((np.cos(phase), np.sin(phase)), 2)
    current = bearings.any(2).astype(float)
    early = bearings[:, :, :2].any(2).astype(float)

    def agreement(poses, clock, reverse=False):
        rel = point - poses[:, clock, None, :2]
        bearing = np.arctan2(rel[:, :, 1], rel[:, :, 0])
        angle = np.deg2rad(poses[:, clock, None, 3])
        if reverse:
            angle = angle + np.pi / 2
        return np.cos(bearing - angle)

    def pool(score, report=current):
        return (score[:, None, :] * report).sum(2) / report.sum(2).clip(min=1)

    initial = agreement(own, 1)
    updated = agreement(own, 3)
    middle = agreement(own, 2)
    joint = np.c_[pool(updated), pool(updated**2), pool(updated - initial), pool(updated - middle, early)]
    # The victim's prior position could explain turns even without sound.
    # Use it only when the casualty is a teammate, at 16 ticks PRE-kill.
    event, _events = load()
    lookup = {(r, tick): j for j, (r, tick) in enumerate(zip(event["r"], event["tick"], strict=True))}
    lost = np.flatnonzero(~t["same"])
    e = np.array([lookup[(t["r"][i], t["tick"][i] - 32)] for i in lost])
    victims = event["j"][e]
    assert (victims // 5 == t["i"][lost] // 5).all()
    casualty = event["x"][e, 0, victims, :3]

    def relative(track, index):
        rel = casualty - track[lost, index, :3]
        dist = np.linalg.norm(rel, axis=1)
        direction = np.arctan2(rel[:, 1], rel[:, 0]) - np.deg2rad(track[lost, index, 3])
        return np.c_[
            np.cos(direction),
            np.sin(direction),
            np.exp(-dist / 500),
            dist.clip(max=2000) / 1000,
            rel[:, 2].clip(-200, 200) / 200,
        ]

    controls = np.zeros((len(own), 15))
    controls[lost] = np.c_[relative(own, 1), relative(own, 3), relative(ally, 3)]
    # Additional controls include turning, translational speed and team
    # movement without any angle-of-cue interaction.
    a = wrap(own[:, 3, 3] - own[:, 1, 3])
    b = wrap(ally[:, 3, 3] - ally[:, 1, 3])
    d = np.linalg.norm(own[:, 3, :2] - own[:, 1, :2], axis=1)
    g = np.linalg.norm(ally[:, 3, :2] - own[:, 3, :2], axis=1)
    u = np.cos(np.deg2rad(own[:, 3, 3] - ally[:, 3, 3]))
    role = np.c_[
        controls,
        abs(a) / 180,
        abs(b) / 180,
        abs(a) > 45,
        abs(b) > 45,
        d / 125,
        d < 30,
        g < 500,
        u,
        t["interim"],
        pool(initial),
        current.sum(2),
        early.sum(2),
    ]
    strong = np.c_[x["align"], role, joint]

    def together(clock, reverse=False):
        link = agreement(ally, clock, reverse)
        return np.c_[pool(link), pool((link > 0.7) & (updated > 0.7)), pool(link * updated) * np.exp(-g[:, None] / 600)]

    result.update(
        stance=np.c_[x["combine"], role],
        focus=strong,
        coordinated=np.c_[strong, together(3)],
        lag_peer=np.c_[strong, together(1)],
        # Perpendicular teammate heading, preserving current position.
        flipped=np.c_[strong, together(3, True)],
    )
    return result


def refit(d, t, y, q, x):
    r = t["r"]
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(g, return_index=True, return_inverse=True)
    groups = r[ix]
    maps = d["map"].to_numpy()[groups]
    folds = dict(
        strict=list(partners(d, groups, 0, "both", True)),
        teams=list(partners(d, groups, 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for sets in folds.values():
        assert (sum(test.astype(int) for _, test in sets) == 1).all()
    out = {s: {} for s in folds}
    contact = y["role"] >= 0
    target = np.column_stack(list(q.values()))
    for name, inputs in x.items():
        total = ridge(inputs, np.c_[contact, y["win"], target].astype(float), r >= 0, b, folds, 90, True)
        conditional = ridge(inputs, target.astype(float), contact, b, folds, 60, True)
        for s in folds:
            a = total[s].clip(0, 1)
            c = conditional[s].clip(0, 1)
            out[s][name] = dict(mass=a[:, 0], win=a[:, 1], direct=a[:, 2:], conditional=c, factor=c * a[:, :1])
        if name in (
            "heading",
            "combine",
            "align",
            "placebo",
            "change",
            "held",
            "stale",
            "latechange",
            "focus",
            "coordinated",
            "stance",
            "lag_peer",
            "flipped",
        ):
            eligible = t["eligible"]
            link = y["link"]
            success = link & q["trade_live"]
            subset = ridge(inputs, np.c_[contact, link, success].astype(float), eligible, b, folds, 90, True)
            via = ridge(inputs, np.c_[link, success].astype(float), eligible & contact, b, folds, 60, True)
            conversion = ridge(inputs, success[:, None].astype(float), link, b, folds, 60, True)
            for s in folds:
                out[s][name]["path"] = (subset[s].clip(0, 1), via[s].clip(0, 1), conversion[s][:, 0].clip(0, 1))
    return out


def compare(d, t, y, targets, out, rows):
    r = t["r"]
    observed = y["role"] >= 0
    for split, models in out.items():
        for m, (label, truth) in enumerate(targets.items()):
            if split != "strict" and label not in ("safe", "deal", "trade", "support"):
                continue
            use = ~t["same"] if label.startswith("trade") else r >= 0
            for method in ("factor", "direct", "fixed", "conditional"):
                if method == "direct" and (split != "strict" or label not in ("safe", "deal", "trade")):
                    continue
                if method in ("fixed", "conditional") and label not in ("safe", "deal", "trade", "support", "partner"):
                    continue
                sel = use & observed if method == "conditional" else use
                ci = bootstrap(d, r[sel])
                loss = {}
                for name, p in models.items():
                    score = p["conditional"][:, m] * models["align"]["mass"] if method == "fixed" else p[method][:, m]
                    loss[name] = (score[sel] - truth[sel]) ** 2
                tests = [("align", "combine"), ("align", "heading"), ("coordinated", "focus")]
                if split == "strict" and label in ("safe", "deal", "support"):
                    tests.extend(
                        [
                            ("align", "placebo"),
                            ("focus", "stance"),
                            ("change", "held"),
                            ("change", "stale"),
                            ("coordinated", "lag_peer"),
                            ("coordinated", "flipped"),
                        ]
                    )
                if method == "factor":
                    loss["direct"] = (models["align"]["direct"][sel, m] - truth[sel]) ** 2
                    tests.append(("align", "direct"))
                for model, ref in tests:
                    a, b = loss[model], loss[ref]
                    rows.append(
                        dict(
                            split=split,
                            method=method,
                            target=label,
                            model=model,
                            ref=ref,
                            n=sel.sum(),
                            events=truth[sel].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )
        if split == "strict":
            ci = bootstrap(d, r)
            for key, truth in dict(mass=observed, win=y["win"]).items():
                for model, ref in [
                    ("align", "combine"),
                    ("align", "heading"),
                    ("align", "placebo"),
                    ("coordinated", "focus"),
                ]:
                    a = (models[model][key] - truth) ** 2
                    b = (models[ref][key] - truth) ** 2
                    rows.append(
                        dict(
                            split=split,
                            method="binary",
                            target=key,
                            model=model,
                            ref=ref,
                            n=len(r),
                            events=truth.sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def alerts(d, t, y, targets, out, rows):
    r = t["r"]
    n = len(r)
    p = out["strict"]
    for key in ("safe", "trade_live", "hot", "late"):
        j = list(targets).index(key)
        use = ~t["same"] if key == "trade_live" else np.ones(n, bool)
        threshold = [0.02, 0.04, 0.08] if key in ("trade_live", "late") else [0.08, 0.12, 0.16, 0.2]
        for model, method in [
            ("align", "factor"),
            ("align", "direct"),
            ("combine", "factor"),
            ("coordinated", "factor"),
        ]:
            prob = p[model][method][:, j]
            for cut in threshold:
                idx = first(r, t["tick"], prob, use & (prob >= cut))
                if len(idx) < 12:
                    continue
                good = targets[key][idx]
                hit = idx[good]
                rows.append(
                    dict(
                        split="calls",
                        target=key,
                        method=method,
                        model=model,
                        cut=cut,
                        n=len(idx),
                        possible=len(np.unique(r[use])),
                        events=good.sum(),
                        rate=good.mean(),
                        pred=prob[idx].mean(),
                        late=(y["lag"][hit] >= 64).sum(),
                        quiet=((y["lag"][hit] >= 64) & (y["fire"][hit] >= 64)).sum(),
                        lead=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                        harm=(y["role"][idx] == 0).sum(),
                        no_exchange=(y["role"][idx] < 0).sum(),
                        **bootstrap(d, r[idx])(good - prob[idx]),
                    )
                )
                if (
                    model == "align"
                    and method == "factor"
                    and ((key == "safe" and cut == 0.12) or (key == "trade_live" and cut == 0.02))
                ):
                    for test in (
                        good & (y["lag"][idx] >= 64) & (y["fire"][idx] >= 64),
                        good,
                        ~good & (y["role"][idx] == 0),
                    ):
                        examples = idx[test]
                        if not len(examples):
                            continue
                        k = examples[prob[examples].argmax()]
                        g = d.iloc[r[k]]
                        print(
                            key,
                            g.pair,
                            g["map"],
                            g["round"],
                            t["tick"][k],
                            t["i"][k] + 1,
                            round(prob[k], 3),
                            "yaw",
                            t["own"][k, :, 3],
                            "reports",
                            t["own_signal"][k].nonzero(),
                            "rival",
                            y["who"][k] + 1,
                            "lag",
                            y["lag"][k],
                            "shot",
                            y["fire"][k],
                            "role",
                            y["role"][k],
                            "trade",
                            targets["trade"][k],
                            "dead",
                            y["death"][k],
                            "win",
                            y["win"][k],
                            flush=True,
                        )


def links(d, t, y, q, pred, rows):
    """Secondary decomposition in live-opponent, loss-side clocks.
    Joint chain of any contact, first HP with original killer, then a
    personal return kill and survival. Swap one stage, hold others fixed.
    No post-pause assignment is required to issue a prediction.
    """
    r = t["r"]
    eligible = t["eligible"]
    contact = y["role"] >= 0
    link = y["link"]
    truth = link & q["trade_live"]
    print("live threat", eligible.sum(), (eligible & contact).sum(), link.sum(), truth.sum(), flush=True)
    for split, models in pred.items():
        paths = {name: p["path"] for name, p in models.items() if "path" in p}
        a, b, c = paths["align"]
        e = a[:, 0]
        l = b[:, 0]
        for stage, sel, target in [
            ("impact", eligible, contact),
            ("who", eligible & contact, link),
            ("close", link, truth),
            ("linked", eligible, link),
            ("chain", eligible, truth),
            ("lock_mass", eligible, truth),
            ("lock_both", eligible, truth),
            ("lock_sign", eligible, truth),
            ("single", eligible, truth),
            ("all_locked", eligible, truth),
        ]:
            scores = {}
            for name, (p, v, w) in paths.items():
                scores[name] = dict(
                    impact=p[:, 0],
                    who=v[:, 0],
                    close=w,
                    linked=p[:, 0] * v[:, 0],
                    chain=p[:, 0] * v[:, 0] * w,
                    lock_mass=e * v[:, 0] * w,
                    lock_both=e * l * w,
                    lock_sign=e * v[:, 0] * c,
                    single=p[:, 2],
                    all_locked=e * v[:, 1],
                )[stage]
            ci = bootstrap(d, r[sel])
            tests = [("align", "combine"), ("align", "heading"), ("focus", "stance")]
            if split == "strict":
                tests.extend(
                    [
                        ("align", "placebo"),
                        ("change", "held"),
                        ("change", "stale"),
                        ("change", "latechange"),
                        ("coordinated", "focus"),
                        ("coordinated", "lag_peer"),
                        ("coordinated", "flipped"),
                    ]
                )
            if stage == "chain":
                scores["direct"] = a[:, 2]
                tests.append(("align", "direct"))
            for method, ref in tests:
                score = scores[method][sel]
                err = (score - target[sel]) ** 2
                other = (scores[ref][sel] - target[sel]) ** 2
                rows.append(
                    dict(
                        split=split,
                        method=stage,
                        target="live_path",
                        model=method,
                        ref=ref,
                        n=sel.sum(),
                        events=target[sel].sum(),
                        pred=score.mean(),
                        brier=err.mean(),
                        base=other.mean(),
                        **ci(other - err),
                    )
                )
            if split == "strict" and stage == "chain":
                score = scores["align"]
                for cut in [0.03, 0.05, 0.1]:
                    idx = first(r, t["tick"], score, eligible & (score >= cut))
                    if len(idx) < 10:
                        continue
                    hit = idx[truth[idx]]
                    rows.append(
                        dict(
                            split="calls",
                            method="chain",
                            target="live_path",
                            model="align",
                            cut=cut,
                            n=len(idx),
                            possible=len(np.unique(r[eligible])),
                            events=len(hit),
                            pred=score[idx].mean(),
                            rate=len(hit) / len(idx),
                            harm=(y["role"][idx] == 0).sum(),
                            late=(y["lag"][hit] >= 64).sum(),
                            quiet=((y["fire"][hit] >= 64) & (y["lag"][hit] >= 64)).sum(),
                            lead=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                            **bootstrap(d, r[idx])(truth[idx] - score[idx]),
                        )
                    )
                    if cut == 0.05:
                        for test in [truth & (y["lag"] >= 64), truth, ~truth]:
                            aidx = idx[test[idx]]
                            if len(aidx):
                                k = aidx[score[aidx].argmax()]
                                g = d.iloc[r[k]]
                                print(
                                    "Chain",
                                    g.pair,
                                    g["map"],
                                    g["round"],
                                    t["tick"][k],
                                    t["i"][k] + 1,
                                    round(score[k], 3),
                                    "reports",
                                    t["own_signal"][k].nonzero(),
                                    "turn",
                                    t["turn"][k],
                                    "rival",
                                    y["who"][k] + 1,
                                    "lag",
                                    y["lag"][k],
                                    "fire",
                                    y["fire"][k],
                                    "role",
                                    y["role"][k],
                                    "success",
                                    truth[k],
                                    "win",
                                    y["win"][k],
                                    flush=True,
                                )


def main():
    d, t, y = sample()
    x = design(t)
    q = outcomes(t, y)
    pred = refit(d, t, y, q, x)
    rows = []
    compare(d, t, y, q, pred, rows)
    links(d, t, y, q, pred, rows)
    alerts(d, t, y, q, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "euclaseview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
