"""Adamite. Is a blocked rival new to the exchange?

Development only. Update Erythrite at 32 or 64 ticks after each trade.
Active requires the trader and at least one opponent still alive and the
round continuing. A rival is geometrically blocked when none of four
body rays is clear at the query. A new pair has no opposing damage in
either direction since round start and no sampled clear body line since
two seconds before the trade. Known means an earlier clear sample but no
damage. Engaged means previous damage, including utility, in this round.
These groups partition all blocked pairs. Clear samples are eight ticks
apart, discount smoke and a recent flash proxy, and ignore viewing angle.
The classification cannot determine perception, communication or intent.

Memory features include directed pair damage, teammate exchanges and
recent step and firearm events weighted by source distance at the prior
eight-tick sample. Compare with an earlier equal window, rotated live
opponents and reversed movement. Motion uses Linarite features plus
Erythrite projected crossing geometry, including existing coarse recent
shot, step and incoming damage signals. Combined adds the memory features.
Older shifts the one-second event window back by a second but retains
the same broad damage and visibility history. A new_signal pair has a
teammate damage exchange within 128 ticks or a rival firearm or step
event in the past 64 ticks scoring above .15. Event score is exp(-age/32
- distance/scale) with scales of 1500 and 750 game units respectively.
The complementary new_quiet bucket can contain weaker emissions.
Recent versus old splits prior damage at 128 ticks. Turn groups use
Erythrite's aim criterion at the query.

Visibility history, poses and last-event times all stop at the query.
Open looks forward up to one second for a new sampled clear line.
Contact means either member damages the other by firearm within that
second, regardless of which damage occurs first. Round end and deaths
can prevent either event. A shot can land between samples.

For blocked pairs directly estimate opening and damage, then compare
training conditional rates integrated over predicted opening likelihood.
Open and contact use logistic forecasts trained only on blocked pairs.
The _all suffix indicates a ridge fit on all live pairs. Alerts retain
the highest score at a round's earliest qualifying reading.
Score new and previously engaged rivals separately. First scores every
blocked rival at the earliest eligible trade reading of a round. Series
intervals resample held forecasts with no refitting. Two complete fits
reuse a single in-memory demo scan.
"""

import filecmp
import os
import time
from pathlib import Path

import erythritevalue16 as e
import linaritevalue16 as l
import numpy as np
import pandas as pd
import roselitevalue16 as q
from pectolitevalue16 import ar, c, logistic

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-adamitevalue.csv"
REPORT = q.OUT / "adamitevalue.csv"
TIMES = np.arange(-128, 129, 16)


def scan(d, records):
    stack = np.tile(records, (len(TIMES), 1))
    stack[:, 1] += np.repeat(TIMES, len(records))
    return q.scan(d, stack)


def history(d, records, pose, start, end, signals):
    prior = records.copy()
    prior[:, 1] -= 128
    n = len(records)
    assert (prior[:, 1] >= start[:n]).all()
    old = e.trace(d, prior, pose[: 9 * n], start[: 9 * n], end)
    arrays = tuple(np.concatenate([a[:-1], b], axis=0) for a, b in zip(old, signals, strict=True))
    np.testing.assert_array_equal(old[0][-1], signals[0][0])
    return arrays


def evidence(z, events, lag, keep, bank):
    m = len(lag)
    pose, _, seen = bank
    step = 16 + lag // 8
    b = z["b"]
    # All earlier direct health damage within the round, including utility.
    hits = events[(events[:, 5] == 0) & (events[:, 6] > 0)]
    rows, rec = c.window(hits, z["r"], z["t"] - 65536, 65536)
    assert (rec[:, 0] == z["r"][rows]).all()
    _, tick, src, dst, gun, _, dmg = rec.T
    valid = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    same = src // 5 == b[rows] // 5
    opponent = np.where(same, dst, src)
    actor = np.where(same, src, dst)
    direct = actor == b[rows]
    time = z["t"][rows] - tick

    def latest(condition):
        chosen = valid & condition
        out = np.full((m, 10), 10**6)
        np.minimum.at(out, (rows[chosen], opponent[chosen]), time[chosen])
        return out

    all_age = latest(direct)
    ever = all_age < 10**6
    shot = latest(direct & (gun == 1))
    support = latest(~direct & same)
    hostile = latest(~direct & ~same)
    hit_after = all_age < lag[:, None]
    history_points = np.arange(25)[None, :]
    hist = seen[history_points, keep[:, None]] & (history_points[:, :, None] < step[:, None, None])
    old = np.where(hist, (step[:, None, None] - history_points[:, :, None]) * 8, 9999).min(1)
    known = old < 9999
    assert not np.any(old < 0)
    recent = all_age <= 128
    # Replay emissions carry no proof of audibility.
    ids, messages = c.window(events, z["r"], z["t"] - 128, 128)
    _, ticks, who, _, fired, kind, _ = messages.T
    gap = z["t"][ids] - ticks
    valid_event = (who >= 0) & (who // 5 != b[ids] // 5)
    s = step[ids] - (gap + 7) // 8
    assert (s >= 0).all() and np.all(s <= step[ids])
    dist = c.norm(pose[s, keep[ids], who, :3] - pose[s, keep[ids], b[ids], :3])

    def cue(k, low, scale):
        chosen = valid_event & (kind == k) & ((fired == 1) | (k == 3)) & (gap >= low) & (gap < low + 64)
        value = np.exp(-(gap - low) / 32 - dist / scale)
        out = np.zeros((m, 10))
        np.maximum.at(out, (ids[chosen], who[chosen]), value[chosen])
        return out

    shots = cue(2, 0, 1500)
    steps = cue(3, 0, 750)
    heard = (shots > 0.15) | (steps > 0.15)

    def info(low):
        def decay(stamp):
            return ((stamp >= low) & (stamp < low + 64)) * np.exp(-(stamp - low) / 32)

        active = time >= low
        exposure = (step[:, None, None] - history_points[:, :, None]) * 8
        window = np.where(hist & (exposure >= low), exposure, 9999).min(1)
        return np.stack(
            [
                decay(latest(direct & same & active)),
                decay(latest(direct & ~same & active)),
                decay(latest(~direct & same & active)),
                decay(latest(~direct & ~same & active)),
                decay(window),
                cue(2, low, 1500),
                cue(3, low, 750),
            ],
            2,
        )

    current = info(0)
    older = info(64)
    state = np.stack([known, ever, recent, hit_after, shot <= 128, old <= 32, np.exp(-old / 48)], 2)
    return dict(
        known=known,
        ever=ever,
        signal=heard,
        teammate=np.minimum(support, hostile) < 128,
        direct_age=all_age,
        prior_age=old,
        current=current,
        older=older,
        state=state,
    )


def design(z, foes, detail, baseline, context, lines):
    aim = np.exp(-detail["err"] / 10)
    transfer = baseline["path"]
    current = baseline["current"]
    values = context["current"]

    def memory(v):
        return np.concatenate([v, v * aim[:, :, None]], 2)

    latest = memory(values)
    earlier = memory(context["older"])
    state = context["state"]
    peer = c.rotate(foes)
    idx = np.arange(len(foes))[:, None]

    def add(*parts):
        return np.concatenate(parts, axis=2)

    return dict(
        current=current,
        motion=transfer,
        turn=baseline["transfer"],
        reverse=add(current, e.paths(z, lines, -1), state, latest),
        combined=add(transfer, state, latest),
        wrong=add(transfer, state[idx, peer], latest[idx, peer]),
        older=add(transfer, state, earlier),
        damage=add(transfer, state, values[:, :, :4]),
        context=add(transfer, state, values[:, :, 4:]),
    )


def cohorts(z, enemy, detail, context):
    blocked = detail["blocked"]
    new = blocked & ~context["ever"] & ~context["known"]
    known = blocked & ~context["ever"] & context["known"]
    engaged = blocked & context["ever"]
    np.testing.assert_array_equal(new.astype(int) + known + engaged, blocked)
    cued = context["signal"] | context["teammate"]
    first = np.isin(np.arange(len(enemy)), np.unique(z["r"], return_index=True)[1])
    turned = detail["turned"]
    return dict(
        all=enemy,
        blocked=blocked,
        first=blocked & first[:, None],
        new=new,
        known=known,
        engaged=engaged,
        recent=engaged & (context["direct_age"] <= 128),
        old=engaged & (context["direct_age"] > 128),
        new_first=new & first[:, None],
        new_signal=new & cued,
        new_quiet=new & ~cued,
        new_turn=new & turned,
        known_turn=known & turned,
        engaged_turn=engaged & turned,
        steady=new & ~turned & (detail["err"] <= 12),
    )


def conditional(truth, pair, mask, cv, foes):
    r, b = np.nonzero(foes)
    risk = mask[r, b]
    rows = np.arange(len(r))
    y = truth["contact"][r, b].astype(float)
    clear = truth["open"][r, b]
    folds = cv[0][:, r], cv[1][:, r]
    contact = {}
    opening = {}
    for key in ("motion", "combined", "wrong", "reverse", "current"):
        x = pair[key][r, b]
        p = logistic(x, folds, rows, clear.astype(float), risk)
        opening[key] = p
        contact[key] = logistic(x, folds, rows, y, risk)
        if key in ("motion", "combined"):
            a = logistic(x, folds, rows, y, risk & clear)
            z = logistic(x, folds, rows, y, risk & ~clear)
            contact["stage_" + key] = a * p + z * (1 - p)
    return opening, contact


def compare(rows, age, s, frame, foes, truth, group, raw):
    r, b = np.nonzero(foes)
    for scope in ("blocked", "first", "new", "known", "engaged", "new_first", "new_signal", "new_quiet"):
        mask = group[scope][r, b]
        if mask.sum() < 25:
            continue
        sub = frame.iloc[r[mask]]
        for task, model, main in (
            ("open", "open", "combined"),
            ("contact", "contact", "combined"),
            ("contact", "contact", "stage_combined"),
            ("open", "open_all", "combined"),
            ("contact", "contact_all", "combined"),
            ("hit", "hit", "combined"),
            ("incoming", "incoming", "combined"),
        ):
            if scope not in ("blocked", "new") and model not in ("contact", "open"):
                continue
            if scope not in ("blocked", "new", "engaged", "first") and main.startswith("stage"):
                continue
            values = raw[model]
            p = np.column_stack([q[mask] for q in values.values()])
            y = truth[task][r[mask], b[mask]]
            at = list(values).index(main)
            loss = (p - y[:, None]) ** 2
            gain = loss - loss[:, at, None]
            ci = c.intervals(sub, np.ones(len(sub)), gain)
            for i, key in enumerate(values):
                if i == at:
                    continue
                rows.append(
                    dict(
                        age=age,
                        split=s,
                        scope=scope,
                        task=model,
                        model=main,
                        ref=key,
                        n=len(sub),
                        score=loss[:, at].mean(),
                        base=loss[:, i].mean(),
                        gain=gain[:, i].mean(),
                        forecast=p[:, at].mean(),
                        observed=y.mean(),
                        positive=y.sum(),
                        series_low=ci["series_low"][i],
                        series_high=ci["series_high"][i],
                    )
                )


def notes(rows, age, frame, z, foes, truth, group, raw, details, memory, times):
    r, b = np.nonzero(foes)
    for scope, flag in group.items():
        if scope == "all":
            continue
        ix = np.flatnonzero(flag[r, b])
        if len(ix) < 2:
            continue
        sub = frame.iloc[r[ix]]
        outcomes = ("open", "contact", "hit", "incoming", "initiative", "pressure")
        y = np.column_stack([truth[k][r[ix], b[ix]] for k in outcomes])
        ci = c.intervals(sub, np.ones(len(sub)), y) if sub.series.nunique() > 1 else None
        for i, k in enumerate(outcomes):
            rows.append(
                dict(
                    age=age,
                    split="observed",
                    scope=scope,
                    task=k,
                    model="combined",
                    n=len(ix),
                    observed=y[:, i].mean(),
                    positive=y[:, i].sum(),
                    forecast=raw[k]["combined"][ix].mean() if k in raw else None,
                    series_low=ci["series_low"][i] if ci else None,
                    series_high=ci["series_high"][i] if ci else None,
                )
            )
    for scope in ("new", "engaged", "blocked"):
        elig = group[scope][r, b]
        for task, main in (("open", "combined"), ("contact", "combined"), ("contact", "stage_combined")):
            p = raw[task][main]
            for cut in (0.10, 0.20, 0.30, 0.40):
                use = np.flatnonzero(elig & (p >= cut))
                if len(use) < 8:
                    continue
                order = np.lexsort((-p[use], z["t"][r[use]], z["r"][r[use]]))
                ix = use[order]
                ix = ix[np.unique(z["r"][r[ix]], return_index=True)[1]]
                if len(ix) < 8:
                    continue
                good = truth[task][r[ix], b[ix]]
                lead = times[task][r[ix], b[ix]]
                ci = c.intervals(frame.iloc[r[ix]], np.ones(len(ix)), good[:, None])
                rows.append(
                    dict(
                        split="alert",
                        age=age,
                        scope=scope,
                        task=task,
                        model=main,
                        cut=cut,
                        n=len(ix),
                        forecast=p[ix].mean(),
                        observed=good.mean(),
                        positive=good.sum(),
                        miss=(~good).sum(),
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                        lead=np.median(lead[good]) / 64 if good.any() else None,
                    )
                )
    for scope in ("new_turn", "engaged", "new_quiet", "known"):
        p = raw["contact"]["combined"]
        for ok in (True, False):
            use = np.flatnonzero(group[scope][r, b] & (truth["contact"][r, b] == ok))
            if not len(use):
                continue
            k = use[p[use].argmax()]
            i, h = r[k], b[k]
            f = frame.iloc[i]
            print(
                "example",
                age,
                scope,
                ok,
                f.pair,
                f["map"],
                f["round"],
                z["t"][i],
                z["b"][i],
                h,
                "prior",
                memory["prior_age"][i, h],
                memory["direct_age"][i, h],
                "p",
                round(p[k], 3),
                "err",
                round(details["err"][i, h], 1),
                "open dealt received",
                *[times[x][i, h] for x in ("open", "hit", "incoming")],
            )


def evaluate(pack, dest):
    began = time.monotonic()
    d, events, records, pose, stats, items, start = pack
    n = len(records)
    now = tuple(x[8 * n :] for x in (pose, stats, items, start))
    frame, z, y, info, lines, stock, pool, enemy, lag, base, keep, end = e.positions(d, events, records, *now)
    signals = e.trace(d, records, now[0], now[3], end)
    detail = e.sequence(z, keep, lag, signals, lines, enemy)
    timeline = history(d, records, pose, start, end, signals)
    memory = evidence(z, events, lag, keep, timeline)
    _, targets, _, timing = l.build(z, stock, pool, enemy, lag, base, info, y, lines, events)
    truth, baseline, dealt = e.outcomes(z, events, info, detail, enemy, base, lag, lines, targets, timing)
    truth["contact"] = truth["hit"] | truth["incoming"]
    times = dict(open=detail["lead"], hit=dealt, incoming=info["hits"], contact=np.minimum(dealt, info["hits"]))
    features = design(z, enemy, detail, baseline, memory, lines)
    rows = []
    for age in (32, 64):
        ix = lag == age

        def cut(group, ix=ix):
            return {k: y[ix] for k, y in group.items()}

        study = frame.loc[ix].reset_index(drop=True)
        sub = cut(z)
        team = {k: targets[k][ix] for k in ("win", "initiative", "pressure", "dead128", "down")}
        groups = cohorts(sub, enemy[ix], cut(detail), cut(memory))
        print("support", age, {k: v.sum().item() for k, v in groups.items()}, round(time.monotonic() - began, 1))
        for s, cv in ar.groups(d, dict(r=sub["r"], frame=study)):
            raw, pred = e.estimate(
                cut(features), enemy[ix], cut(truth), cv, stock[ix], pool["ready"][ix], team, info["net"][ix]
            )
            raw["open_all"], raw["contact_all"] = raw["open"], raw["contact"]
            raw["open"], raw["contact"] = conditional(cut(truth), cut(features), groups["blocked"], cv, enemy[ix])
            compare(rows, age, s, study, enemy[ix], cut(truth), groups, raw)
            if s == "strict":
                notes(rows, age, study, sub, enemy[ix], cut(truth), groups, raw, cut(detail), cut(memory), cut(times))
            report = []
            for task, bank in pred.items():
                primary = ["combined"] if task != "win" else ["price_combined", "baseline"]
                c.assess(report, sub, study, s, "team_" + task, team[task], bank, primary)
            for row in report:
                row["age"] = age
            rows.extend(report)
            print(s, round(time.monotonic() - began, 1))
    out = pd.DataFrame(rows)
    assert not out.duplicated(["age", "split", "scope", "task", "model", "ref", "cut"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print(len(out), round(time.monotonic() - began, 1))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = q.trades()
    study(*pack, *scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()
