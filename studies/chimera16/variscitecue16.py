"""Variscite. One second of clean lead before an unseen fight.

Development only. From Pecan's regular preplant pauses, keep each unique
opposing pair within 800 units where at least one endpoint has two nearby
opponents and no current static body ray to or from any enemy. Keep the
first qualifying orientation, whose first endpoint is A and other endpoint
is B. Exclude a pair if either player fired a gun or participated as source
or victim of positive opposing HP damage (any weapon) during ticks -63..0.
Never exclude any row on the basis of future events or round duration.

Primary fixed before scoring: summed Brier on three states in strict folds,
Paths versus Base. A wounds B first, B wounds A first, or neither.
For a positive forecast to be correct, neither A nor B may fire a gun or
deal or receive opposing HP damage through +63. The very first positive
opposing HP damage involving either at +64..192 must be a unique directed
gun hit between the two. Ties with other damage, unrelated or early
events, non-gun first HP and no contact are null. Shots from +64 onward
are unrestricted. This is not a measure of where shots were aimed.
Round ends stop observation. No earlier alerts are recycled as successes.

Base includes observed pose, equipment, current and past aim, movement,
cue flags, lateral openings and clipped projections through one second.
Paths adds Pecan's seven options per player: stay or six headings 60
degrees apart. Use predicted alignment and potential unblocked lines
across 49 path combinations from 0.5 through 2s. Freeze stance, smoke
and aim. Floor and wall probes are approximate, not a physical simulator.
These are speculative opportunities for a spectator, not perception.
Train a direct meeting classifier, then conditional first damage direction
on qualifying training pairs only. Apply both at the original cutoff.
Clipped fold scaling, ridge logistic with penalty 80. Score each unique
pair equally. Windows can share a pause, player and round.

All secondary tests exploratory. Wrong cycles projected features across
the hidden endpoint's original nearby enemies. Back reverses the heading
weights, Flat uses equal moving directions, Solo moves one at a time.
Meeting and Direction test each classification stage. Unfiltered omits
the lead requirement during fitting only. Survival predicts avoiding early
activity, then a qualifying meeting conditional on surviving that interval.
Both are assessed on exactly the primary labels. Conversion predicts a
clean hit whose source also kills that opponent by firearm at the hit or
within two seconds thereafter. Every eligible pair enters that score.
After observing high early activity among direct forecasts, Basic and
Rival repeat the Survival decomposition. Hold Fan's damage direction
head and conversion prices fixed. Basic uses Base movement features,
Rival combines distance and aim controls with movement, log opening
scores, and the largest alternative threat faced by either player.
Plain scores Rival features in one shot. Arrival estimates any first
pair hit, then whether the first second remains quiet given such a hit.
Anchor fits the Arrival factorization on Base features. The same Fan
direction estimates are used as in Arrival. New_direction also changes the conditional assignment to Rival's.
These stages are trained from actual training labels, integrated as
probabilities without conditioning on any held outcomes.

Calls take the highest qualified probability at the first eligible pause
per round meeting the threshold. Matched uses the same earliest pause for
both models, even when one is below threshold, allowing each to choose
its top pair at that pause. Volume100 uses a retrospective threshold.
Lead in seconds on correct calls begins at the pause, with action lead
to the first firearm discharge or opposing HP event and damage lead to
the first wound. Strict excludes event, map and teams. Transfer refits
overlap. Intervals resample series with predictions fixed. Positive gains
lower losses. Printed examples use 1-based side slots.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from pecancue16 import CACHE, features, roster, start
from peonycue16 import slot
from quincecue16 import odds
from teakcue16 import stats


def landmarks(rows):
    d = development()[0]
    f = d.iloc[rows].reset_index(drop=True)
    earliest = d.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    r = np.unique(earliest, return_index=True)[1][earliest[rows]]
    tick = np.zeros(len(rows), int)
    for (series, demo), idx in f.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            bounds = z["rounds"][f["round"].to_numpy()[idx] - 1]
        tick[idx] = bounds[:, 0] + f.seconds.to_numpy()[idx] * 64
        assert np.all(tick[idx] <= bounds[:, 1])
    return r, tick


def labels(c):
    u = c["u"]
    a, b = c["a"], c["b"]
    k = c["k"][u]
    link = np.minimum(a, b) * 5 + np.maximum(a, b) - 5
    pair = 25 * k + link
    order = np.unique(pair, return_index=True)[1]
    assert (k[order][1:] >= k[order][:-1]).all()
    rows = c["allrows"]
    r, tick = landmarks(rows)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[ev[:, 5] <= 2]
    with np.load(OUT / "edgeboard-labels-local.npz") as z:
        np.testing.assert_array_equal(rows, z["r"])
        verify = z["time"]
    info = np.zeros((len(a), 9), int)
    for pause, idx in pd.Series(order).groupby(k[order], sort=True):
        ids = idx.to_numpy()
        base = r[pause]
        lo, hi = np.searchsorted(ev[:, 0], [base, base + 1])
        _, t, i, j, gun, kind, hp = ev[lo:hi].T
        dt = t - tick[pause]
        opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hurt = opp & (kind == 0) & (hp > 0)
        fire = (kind == 2) & (i >= 0) & (gun == 1)
        active = fire | hurt
        prior = (dt >= -63) & (dt <= 0)
        future = (dt > 0) & (dt <= 192)
        mask = np.zeros(10, bool)
        mask[i[prior & active]] = True
        mask[j[prior & hurt]] = True
        shots = np.full(10, 999)
        shot = future & fire
        np.minimum.at(shots, i[shot], dt[shot])
        x, y = a[ids], b[ids]
        known = verify[pause]
        raw = np.full((10, 10), 193)
        sel = hurt & future & (gun == 1)
        np.minimum.at(raw, (i[sel], j[sel]), dt[sel])
        np.testing.assert_array_equal(raw[x, y], known[x * 5 + y % 5])
        np.testing.assert_array_equal(raw[y, x], known[y * 5 + x % 5])
        for h, p, q in zip(ids, x, y, strict=True):
            past = mask[p] or mask[q]
            involved = (i == p) | (i == q) | (j == p) | (j == q)
            positive = dt[hurt & future & involved].min(initial=999)
            lead = min(positive, shots[p], shots[q])
            first = hurt & involved & (dt == positive) & future
            forward = (i == p) & (j == q) & (gun == 1)
            reverse = (j == p) & (i == q) & (gun == 1)
            same = positive <= 192 and forward[first].all()
            back = positive <= 192 and reverse[first].all()
            source = forward if same else reverse
            kill = (kind == 1) & source & (dt >= positive) & (dt <= positive + 128)
            conversion = (same or back) and kill.any()
            info[h] = [past, positive, lead, same, back, conversion, dt[kill].min(initial=999), shots[p], shots[q]]
    valid = order[~info[order, 0].astype(bool)]
    _, hp, lead, same, back, kill, death, sa, sb = info[valid].T
    person = c["i"][u[valid]]
    np.testing.assert_array_equal(person, a[valid])
    any_hit = (same + back) > 0
    early = lead < 64
    yes = any_hit & ~early
    assert np.all((hp[yes] >= lead[yes]) & (hp[yes] <= 192))
    indices = k[valid]
    assert len(np.unique(pair[valid])) == len(valid)
    with np.load(OUT / "islegrid-local.npz") as z:
        np.testing.assert_array_equal(rows, z["r"])
        folds = {
            s: (z[s + "_train"][:, indices], z[s + "_test"][:, indices]) for s in ("strict", "maps", "teams", "extra")
        }
    frame = c["frame"].iloc[u[valid]].reset_index(drop=True)
    print(
        "pairs",
        len(order),
        len(valid),
        "pauses",
        len(np.unique(indices)),
        "rounds",
        len(np.unique(r[indices])),
        "any",
        any_hit.sum(),
        "early",
        early.sum(),
        "clean",
        yes.sum(),
        "forward",
        same[yes].sum(),
        "convert",
        kill[yes].sum(),
        flush=True,
    )
    return dict(
        indices=indices,
        h=valid,
        a=a[valid],
        b=b[valid],
        r=r[indices],
        tick=tick[indices],
        hp=hp,
        lead=lead,
        kill=kill.astype(bool),
        death=death,
        sa=sa,
        sb=sb,
        any=any_hit,
        early=early,
        yes=yes,
        forward=same.astype(bool),
        frame=frame,
        folds=folds,
    )


def data():
    assert CACHE.exists()
    c = roster()
    start(c)
    x = features(c)
    d = labels(c)
    mats = {k: v[d["h"]].astype(float) for k, v in x.items()}
    mats["rival"] = rivals(c, d, mats)
    return d, mats


def rivals(c, d, mat):
    k = d["indices"]
    a = d["a"]
    b = d["b"]
    link = np.minimum(a, b) * 5 + np.maximum(a, b) - 5
    with np.load(OUT / "triggerpath-local.npz") as z:
        np.testing.assert_array_equal(z["r"], c["allrows"])
        lines = z["x"]
    with np.load(OUT / "edgeboard-local.npz") as z:
        state = z["state"]

    def others(i, j):
        enemy = np.arange(5)[None, :] + 5 * (1 - i[:, None] // 5)
        index = np.minimum(i[:, None], enemy) * 5 + np.maximum(i[:, None], enemy) - 5
        opp = enemy != j[:, None]
        g = lines[k[:, None], index]
        own = state[k[:, None], 5 * i[:, None] + enemy % 5]

        def peak(v):
            return (v * opp).max(1)

        return np.c_[
            peak(own[:, :, 0]),
            peak(own[:, :, 2] * own[:, :, 0]),
            peak(own[:, :, 3] * own[:, :, 0]),
            peak(own[:, :, 9]),
            peak(own[:, :, 10]),
            peak(g[:, :, 2]),
            peak(g[:, :, 4]),
            peak(g[:, :, 5]),
            peak(g[:, :, 8]),
        ]

    alternative = np.maximum(others(a, b), others(b, a))
    g = lines[k, link]
    base = mat["base"]
    fan = mat["fan"][:, -8:]
    core = base[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 25, 26, 27, 28, 29, 30, 31, 32]]
    movement = np.c_[g[:, [1, 2, 3, 4, 5, 7, 8]], fan[:, [0, 3, 4, 5, 6, 7]]]
    # Diminishing returns. An alternative contact can prevent the pair
    # satisfying the quiet-period requirement, even if it eventually meets.
    signals = np.c_[movement, alternative]
    return np.c_[core, signals, np.log1p(30 * signals[:, [2, 3, 7, 8, 10, 11, 12, 18, 19]])]


def followup(d, mat, split, bank, convert):
    train, test = d["folds"][split]
    y = d["yes"]
    early = d["early"]
    any_hit = d["any"]
    fwd = d["forward"]
    n = len(y)
    qside = bank["fan"] / bank["fan"].sum(1, keepdims=True).clip(min=1e-12)
    rate = convert["fan"] / bank["fan"].clip(min=1e-12)
    for method, feature in [("basic", "base"), ("rival", "rival")]:
        x = mat[feature]
        delayed = np.zeros(n)
        lead = np.zeros(n)
        direction = np.zeros(n)
        alt = np.zeros(n)
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            delayed[b] = (1 - odds(x, a, b, early)) * odds(x, a & ~early, b, y)
            if method == "basic":
                lead[b] = odds(x, a, b, any_hit) * odds(x, a & any_hit, b, y)
            if method == "rival":
                direction[b] = odds(x, a & y, b, fwd)
                lead[b] = odds(x, a, b, any_hit) * odds(x, a & any_hit, b, y)
                alt[b] = odds(x, a, b, y)
        prob = delayed[:, None] * qside
        bank[method] = prob
        convert[method] = prob * rate
        if method == "basic":
            bank["anchor"] = lead[:, None] * qside
        if method == "rival":
            bank["arrival"] = lead[:, None] * qside
            bank["plain"] = alt[:, None] * qside
            bank["new_direction"] = delayed[:, None] * np.c_[direction, 1 - direction]
    convert["anchor"] = bank["anchor"] * rate
    convert["arrival"] = bank["arrival"] * rate
    convert["survival"] = bank["survival"] * rate


def comparisons(d, held, bank, split, rows, mode):
    y = d["yes"] if mode == "wound" else d["yes"] & d["kill"]
    for ref, model in [
        ("base", "arrival"),
        ("anchor", "arrival"),
        ("fan", "arrival"),
        ("base", "survival"),
        ("basic", "survival"),
        ("survival", "rival"),
        ("basic", "rival"),
        ("rival", "arrival"),
        ("rival", "new_direction"),
        ("plain", "rival"),
        ("fan", "rival"),
    ]:
        if model not in bank or ref not in bank:
            continue
        left = measures(d, bank[ref], y)
        right = measures(d, bank[model], y)
        for task in ("ordered", "meeting", "direction", "nll"):
            if task == "direction" and model != "new_direction":
                continue
            m = held & y if task == "direction" else held
            a, b = left[task][m], right[task][m]
            rec = dict(
                task=task,
                target=mode,
                split=split,
                model=model,
                ref=ref,
                scope="all",
                n=m.sum(),
                events=y[m].sum(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                forecast=bank[model][m].sum(1).mean(),
                previous=bank[ref][m].sum(1).mean(),
                **stats(d["frame"].loc[m], a - b),
            )
            rows.append(rec)
            if task == "ordered" and mode == "wound" and (split == "strict" or (ref, model) == ("survival", "rival")):
                print(
                    "advance",
                    split,
                    ref,
                    model,
                    *[round(rec[k], 8) for k in ("base", "score", "gain", "series_low", "series_high")],
                    flush=True,
                )


def estimate(d, mat, split):
    train, test = d["folds"][split]
    held = test.any(0)
    assert held.sum() == test.sum()
    n = len(held)
    y = d["yes"]
    fwd = d["forward"]
    bank = {}
    convert = {}
    for key, raw in mat.items():
        if key == "rival":
            continue
        if split != "strict" and key not in ("base", "fan", "flat"):
            continue
        p = np.zeros(n)
        assign = np.zeros(n)
        success = np.zeros((n, 2))
        any_hit = np.zeros(n)
        hazard = np.zeros(n)
        direct = np.zeros(n)
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            assert not (a & b).any()
            p[b] = odds(raw, a, b, y)
            assign[b] = odds(raw, a & y, b, fwd)
            if key in ("fan", "base"):
                for k, source in enumerate((fwd, ~fwd)):
                    success[b, k] = odds(raw, a & y & source, b, d["kill"])
            if key == "fan":
                any_hit[b] = odds(raw, a, b, d["any"])
                hazard[b] = (1 - odds(raw, a, b, d["early"])) * odds(raw, a & ~d["early"], b, y)
                direct[b] = odds(raw, a, b, y & d["kill"])
        sides = np.c_[assign, 1 - assign]
        bank[key] = p[:, None] * sides
        if key in ("fan", "base"):
            convert[key] = bank[key] * success
        if key == "fan":
            bank.update(unfiltered=any_hit[:, None] * sides, survival=hazard[:, None] * sides)
            convert["direct"] = direct[:, None] * sides

    def conditional(q):
        return q / q.sum(1, keepdims=True).clip(min=1e-9)

    bank["meeting"] = bank["fan"].sum(1, keepdims=True) * conditional(bank["base"])
    bank["direction"] = bank["base"].sum(1, keepdims=True) * conditional(bank["fan"])
    followup(d, mat, split, bank, convert)
    return held, bank, convert


def measures(d, p, y):
    i = np.arange(len(p))
    source = (~d["forward"]).astype(int)
    prob = p.sum(1)
    assert (p >= 0).all() and (prob <= 1 + 1e-9).all()
    truth = np.eye(3)[np.where(y, source, 2)]
    full = np.c_[p, 1 - prob]
    cond = p[:, 0] / prob.clip(min=1e-12)
    nll = -np.log(np.where(y, p[i, source], 1 - prob).clip(min=1e-14))
    return dict(
        ordered=((truth - full) ** 2).sum(1), meeting=(prob - y) ** 2, direction=(cond - d["forward"]) ** 2, nll=nll
    )


def results(d, held, bank, split, rows, mode):
    y = d["yes"] if mode == "wound" else d["yes"] & d["kill"]
    new = measures(d, bank["fan"], y)
    first = np.zeros(len(y), bool)
    first[np.unique(d["r"], return_index=True)[1]] = True
    for key, p in bank.items():
        if key in ("fan", "rival", "basic", "new_direction", "plain", "arrival", "anchor"):
            continue
        values = measures(d, p, y)
        for task, b in new.items():
            if task == "nll" and key not in ("base", "survival"):
                continue
            if task == "direction" and key in ("survival", "unfiltered", "meeting", "direction", "direct"):
                continue
            if task == "meeting" and key in ("meeting", "direction"):
                continue
            m = held & y if task == "direction" else held
            for scope, subset in [("all", m), ("first_pair", m & first), ("rapid", m & d["early"])]:
                if scope != "all" and (task != "ordered" or key != "base" or split != "strict"):
                    continue
                a = values[task][subset]
                second = b[subset]
                pred = bank["fan"][subset]
                obs = y[subset]
                src = d["forward"][subset]
                correct = obs & (src == (pred.argmax(1) == 0))
                old = obs & (src == (p[subset].argmax(1) == 0))
                rec = dict(
                    task=task,
                    target=mode,
                    split=split,
                    model="fan",
                    ref=key,
                    scope=scope,
                    n=len(a),
                    events=obs.sum(),
                    base=a.mean(),
                    score=second.mean(),
                    gain=(a - second).mean(),
                    old=old.sum(),
                    correct=correct.sum(),
                    forecast=pred.sum(1).mean(),
                    previous=p[subset].sum(1).mean(),
                    **stats(d["frame"].loc[subset], a - second),
                )
                rows.append(rec)
                if task == "ordered" and scope == "all" and (key == "base" or split == "strict"):
                    print(
                        "score",
                        split,
                        mode,
                        key,
                        len(a),
                        obs.sum(),
                        rec["old"],
                        rec["correct"],
                        *[round(rec[k], 8) for k in ("base", "score", "gain", "series_low", "series_high")],
                        flush=True,
                    )


def calls(d, held, bank, split, rows, mode):
    target = d["yes"] if mode == "wound" else d["yes"] & d["kill"]
    frame = d["frame"]
    pair = d["a"] * 10 + d["b"]
    source = (~d["forward"]).astype(int)

    def best(q):
        use = np.flatnonzero(held)
        order = use[np.lexsort((pair[use], -q[use], d["indices"][use]))]
        return order[np.unique(d["indices"][order], return_index=True)[1]]

    def first(ids):
        rank = ids[np.lexsort((d["tick"][ids], d["r"][ids]))]
        return rank[np.unique(d["r"][rank], return_index=True)[1]]

    def episode(k, conf, side, reason):
        f = frame.iloc[k]
        a, b = d["a"][k], d["b"][k]
        print(
            "example",
            reason,
            f.demo,
            f["round"],
            d["r"][k],
            d["tick"][k],
            f.seconds,
            "called",
            slot(a if side[k] == 0 else b),
            slot(b if side[k] == 0 else a),
            round(conf[k], 4),
            "base",
            round(bank["base"][k].sum(), 4),
            "actual",
            d["lead"][k],
            d["hp"][k],
            slot(a if source[k] == 0 else b) if d["any"][k] else "none",
            d["death"][k],
            f.win,
            flush=True,
        )

    for event in ("pair", "named"):

        def confidence(p, event=event):
            return p.sum(1) if event == "pair" else p.max(1)

        shared = np.maximum(confidence(bank["base"]), confidence(bank["fan"]))
        shared_top = best(shared)
        for name, p in bank.items():
            if name not in (
                "fan",
                "base",
                "survival",
                "flat",
                "direct",
                "unfiltered",
                "arrival",
                "rival",
                "basic",
                "anchor",
            ):
                continue
            if split != "strict" and name not in ("fan", "base", "survival", "rival", "arrival", "anchor"):
                continue
            q = confidence(p)
            pick = p.argmax(1)
            hit = target & ((pick == source) if event == "named" else True)
            selected = best(q)
            assert np.array_equal(d["indices"][selected], d["indices"][shared_top])
            if split == "strict":
                edges = [0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.20, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8]
                bins = np.digitize(q, edges) - 1
                for label in np.unique(bins):
                    m = held & (bins == label)
                    rows.append(
                        dict(
                            task="calibration",
                            scope=event,
                            model=name,
                            target=mode,
                            split=split,
                            n=m.sum(),
                            threshold=edges[label],
                            forecast=q[m].mean(),
                            events=hit[m].sum(),
                            rate=hit[m].mean(),
                        )
                    )
            peaks = np.zeros(d["r"].max() + 1)
            np.maximum.at(peaks, d["r"][held], q[held])
            level = np.sort(peaks)[-100]
            offers = [("volume100", level, first(selected[q[selected] >= level]))]
            levels = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5) if split == "strict" else (0.10,)
            for cut in levels:
                offers.append(("call", cut, first(selected[q[selected] >= cut])))
                if name in ("base", "fan", "survival", "rival", "arrival", "anchor"):
                    valid = shared[shared_top] >= cut
                    chosen = selected[valid]
                    offers.append(("matched", cut, first(chosen)))
            for typ, cut, ids in offers:
                if not len(ids):
                    continue
                good = ids[hit[ids]]
                early = d["early"][ids]
                success = source[good] == pick[good]
                rows.append(
                    dict(
                        task=typ,
                        scope=event,
                        model=name,
                        target=mode,
                        split=split,
                        threshold=cut,
                        n=len(ids),
                        events=len(good),
                        false=len(ids) - len(good),
                        correct=success.sum(),
                        rate=hit[ids].mean(),
                        forecast=q[ids].mean(),
                        early=early.sum(),
                        too_early=(early & d["any"][ids]).sum(),
                        outside=(~early & ~d["any"][ids] & (d["hp"][ids] <= 192)).sum(),
                        absent=(~early & (d["hp"][ids] > 192)).sum(),
                        ignored=(target[ids] & ~hit[ids]).sum(),
                        converted=d["kill"][good].sum(),
                        action=d["lead"][good].mean() / 64 if len(good) else np.nan,
                        damage=d["hp"][good].mean() / 64 if len(good) else np.nan,
                        minimum=d["lead"][good].min() / 64 if len(good) else np.nan,
                    )
                )
                if (
                    typ == "volume100"
                    and name == "arrival"
                    and mode == "wound"
                    and event == "pair"
                    and split == "strict"
                ):
                    rank = ids[np.argsort(-q[ids])]
                    for reason, m in [
                        ("good", hit & (source == pick) & d["kill"]),
                        ("reverse", hit & (source != pick)),
                        ("miss", ~hit & ~d["early"]),
                        ("early", d["early"]),
                        ("long", hit & (d["lead"] > 112)),
                    ]:
                        keep = rank[m[rank]]
                        if len(keep):
                            episode(keep[0], q, pick, reason)


def main():
    d, mat = data()
    rows = []
    for split in d["folds"]:
        held, wound, kill = estimate(d, mat, split)
        for mode, bank in [("wound", wound), ("kill", kill)]:
            results(d, held, bank, split, rows, mode)
            comparisons(d, held, bank, split, rows, mode)
            calls(d, held, bank, split, rows, mode)
    pd.DataFrame(rows).to_csv(OUT / "variscitecue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
