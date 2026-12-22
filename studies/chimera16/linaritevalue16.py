"""Linarite. What follows a post-trade burst?

Development spectator analysis. Start with Roselite firearm trades.
Update 16 and 32 ticks later if the trader and at least one enemy
remain alive and the round continues. These cohorts are conditional
on reaching each pause. All comparators are refit on the same cohort.
Opening uses the original poses. Current uses updated Roselite features.
View adds angular changes, aim, range and two-way exposed lines.
Rhythm adds trader follow-up shots and burst interactions with exposure.
Active additionally includes recent damage from and to the trader.
Duel scores each surviving foe for dealing or taking first damage and
normalizes summed probabilities above one. Passive removes the trader's
post-trade shot counts, Heading freezes aim at the trade and Swap rotates
foe features among living enemies. Same-tick first foes split credit.
Before uses the equally long interval through the trade instead. Wrong
rotates the actor within the living team. Team includes other gunfire
and step emissions, which do not establish hearing. Firearm events do
not tell us the intended target. Current and projected clear lines use
static geometry and smoke and flash approximations.

All outcomes begin strictly after the pause. Initiative is trader gun
damage before any incoming gun damage in the next second. Pressure
means the reverse. Same-tick outcomes count only as contact. Return is
a strict firearm kill of the trader by the original trade +96. These
categories are descriptive. A burst cannot be interpreted as an
intervention or as a cause of the next event. Round ends stop observation.
Win stages average conditional training prices over predicted future
five-second casualty margins. Series intervals resample fixed forecasts.
Two scoring runs share a single raw weapon and pose scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import roselitevalue16 as q
from roselitevalue16 import OUT, ar, bu, c, j, jo, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-linaritevalue.csv"
REPORT = OUT / "linaritevalue.csv"
DT = (0, 16, 32)


def scan(world, records):
    x = np.tile(records, (len(DT), 1))
    x[:, 1] += np.repeat(DT, len(records))
    return q.scan(world, x)


def rounds(frame):
    end = np.zeros(len(frame), int)
    for (series, demo), ix in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as data:
            end[ix] = data["rounds"][frame.iloc[ix]["round"].to_numpy(int) - 1, 1]
    return end


def positions(d, events, records, pose, stats, items, start):
    r, t, b, f, prior, v = records.T
    n = len(r)
    settled = rounds(d.iloc[r].reset_index(drop=True))
    time = np.repeat(DT, n)
    take = np.arange(len(time)) % n
    x = pose[:, -1]
    index = np.arange(len(x))
    alive = x[:, :, 5] > 0
    same = np.arange(10) // 5 == b[take, None] // 5
    still = alive[index, b[take]] & ~alive[index, f[take]] & ~alive[index, v[take]] & (alive & ~same).any(1)
    eligible = still & still[take] & (t[take] + time < settled[take])
    assert (eligible[:n] <= still[:n]).all()
    use = np.flatnonzero(eligible)
    keep = take[use]
    lag = time[use]
    frame = d.iloc[r[keep]].reset_index(drop=True)
    frame["seconds"] = (t[keep] + lag - start[use]) / 64
    z = dict(
        r=r[keep],
        t=t[keep] + lag,
        b=b[keep],
        f=f[keep],
        v=v[keep],
        old=(t - prior)[keep],
        same=same[use],
        live=alive[use],
        x=pose[use],
        stats=stats[use],
        items=items[use],
    )
    y, info = q.labels(frame, z, events)
    lines = q.lanes(frame, z)
    stock, pool, _, enemy = q.features(frame, z, info, lines)
    lookup = np.full(n, -1)
    lookup[use[lag == 0]] = np.flatnonzero(lag == 0)
    base = lookup[keep]
    assert np.all(base >= 0)
    np.testing.assert_array_equal(z["t"][base] + lag, z["t"])
    print("cohorts", np.unique(lag, return_counts=True)[1])
    return frame, z, y, info, lines, stock, pool, enemy, lag, base


def cues(z, events, lag):
    n = len(lag)
    r, block = c.window(events, z["r"], z["t"] - 65, 193)
    _, clock, src, dst, gun, kind, dmg = block.T
    age = z["t"][r] - clock
    hit = (kind == 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (dmg > 0)
    shot = (kind == 2) & (gun == 1)
    step = kind == 3

    def counts(mask, slot=src):
        ok = mask & (slot >= 0)
        out = np.zeros((n, 10))
        np.add.at(out, (r[ok], slot[ok]), 1)
        return out

    def first(mask):
        out = np.full(n, 999)
        active = mask & (age < 0)
        np.minimum.at(out, r[active], -age[active])
        return out

    def recent(delta):
        stamp = age - delta
        keep = (stamp >= 0) & (stamp < lag[r])
        result = np.full((n, 10), 999)
        use = shot & keep & (src >= 0)
        np.minimum.at(result, (r[use], src[use]), stamp[use])
        return dict(
            shot=counts(shot & keep),
            early=counts(shot & keep & (stamp >= lag[r] / 2)),
            step=counts(step & keep),
            incoming=counts(hit & keep, dst),
            outgoing=counts(hit & keep),
            last=np.exp(-result / 10),
        )

    b = z["b"][r]
    return (
        recent(0),
        recent(lag[r]),
        dict(out=first(hit & (src == b)), into=first(hit & (dst == b)), shoot=first(shot & (src == b))),
    )


def aim(z, lines, enemy):
    r = np.arange(len(enemy))
    b = z["b"]
    x = z["x"][:, -1]
    own = x[r, b, None]
    ahead = j.e.angles(own, x, w.h.face(own))
    back = j.e.angles(x, own, w.h.face(x))
    visible = lines[r, b, :, 0] * enemy
    reverse = lines[r, :, b, 0] * enemy
    near = np.exp(-c.norm(own[:, :, :3] - x[:, :, :3]) / 950)
    front = np.exp(-ahead / 10) * near * enemy
    behind = np.exp(-back / 10) * near * enemy
    peak = np.maximum(visible, lines[r, b, :, 1:3].mean(2) * enemy)
    danger = np.maximum(reverse, lines[r, :, b, 1:3].mean(2) * enemy)
    return dict(
        own=front * peak,
        rival=behind * danger,
        exposed=reverse,
        seen=visible,
        align=front,
        threat=behind,
        current=front * visible,
        under=behind * reverse,
    )


def build(z, stock, pool, enemy, lag, base, info, y, lines, events):
    r = np.arange(len(enemy))
    b = z["b"]
    now, before, after = cues(z, events, lag)
    aim_ = aim(z, lines, enemy)
    peer = c.rotate(z["live"])[r, b]
    pose = z["x"][:, -1]
    forward = w.h.face(pose[r, b])
    angle = w.h.angle(forward, forward[base])
    gain = (aim_["own"] - aim_["own"][base]).max(1)
    danger = aim_["rival"].max(1)
    focus = aim_["own"].max(1)
    cover = (aim_["exposed"][base] - aim_["exposed"]).max(1)
    shift = (aim_["rival"] - aim_["rival"][base]).max(1)
    scores = np.column_stack([val.max(1) for val in aim_.values()])
    extra = np.c_[scores, scores[base], gain, shift, cover, angle.clip(max=90) / 30]
    view = np.c_[pool["ready"], extra]

    def activity(source, role, damage):
        count = source["shot"][r, role]
        early = source["early"][r, role]
        fired = count > 0
        burst = count >= 2
        last = source["last"][r, role]
        stopped = (early > 0) & (early == count)
        impulse = np.column_stack([count / 4, fired, burst, last, stopped, early == 0])
        if damage:
            impulse = np.c_[impulse, source["outgoing"][r, role] > 0, source["incoming"][r, role] > 0]
        return np.column_stack(
            [
                impulse,
                np.column_stack([fired, burst, last]) * focus[:, None],
                np.column_stack([fired, burst, last]) * danger[:, None],
                fired * gain,
                fired * shift,
            ]
        )

    rhythm = activity(now, b, False)
    active = activity(now, b, True)
    cohort = []
    for same in (enemy, z["same"] & z["live"] & (np.arange(10) != b[:, None])):
        for key in ("shot", "step", "outgoing", "incoming"):
            cohort.append(((now[key] > 0) & same).sum(1) / 3)
    tables = dict(
        stock=stock,
        opening=pool["ready"][base],
        current=pool["ready"],
        frozen=pool["current"],
        view=view,
        rhythm=np.c_[view, rhythm],
        active=np.c_[view, active],
        before=np.c_[view, activity(before, b, True)],
        wrong=np.c_[view, activity(now, peer, True)],
        team=np.c_[view, active, np.column_stack(cohort)],
        plain=np.c_[view, now["outgoing"][r, b] > 0, now["incoming"][r, b] > 0],
        turn=np.c_[view, active, active[:, :4] * angle[:, None].clip(max=60) / 30],
    )
    targets = {k: y[k] for k in ("hit", "fire", "dead128", "dead320", "down", "up", "win")}
    targets.update(
        initiative=(after["out"] <= 64) & (after["out"] < after["into"]),
        pressure=(after["into"] <= 64) & (after["into"] < after["out"]),
        reply=info["traded"] <= 96 - lag,
        burst_next=after["shoot"] <= 16,
    )
    np.testing.assert_array_equal(targets["fire"], after["out"] <= 64)
    np.testing.assert_array_equal(targets["hit"], after["into"] <= 64)
    count = now["shot"][r, b]
    fresh = (now["outgoing"][r, b] == 0) & (now["incoming"][r, b] == 0)
    attack = count > 0
    visible = aim_["seen"].max(1) > 0
    vulnerable = aim_["exposed"].max(1) > 0
    groups = dict(
        all=np.ones(len(z["r"]), bool),
        fired=attack,
        burst=count >= 2,
        one=count == 1,
        quiet=~attack,
        fresh=fresh,
        fresh_fired=fresh & attack,
        fresh_burst=fresh & (count >= 2),
        fresh_quiet=fresh & ~attack,
        open_fired=attack & vulnerable,
        open_quiet=(~attack) & vulnerable,
        clear_fired=attack & visible,
        covered=~vulnerable,
        clean_open=fresh & vulnerable,
        pressing=attack & (focus >= 0.1),
        under=attack & (danger >= 0.1),
        exposed=fresh & attack & vulnerable,
        unexposed=fresh & attack & ~vulnerable,
        exposed_quiet=fresh & ~attack & vulnerable,
        turned=attack & (angle >= 12),
        locked=attack & (angle < 12),
    )
    timing = dict(count=count, angle=angle, focus=focus, danger=danger, death=info["death"][r, b], **after)
    return tables, targets, groups, timing


def score(tables, target, net, cv):
    x, keys = bu.shared(tables, np.empty((len(net), 0)))
    truth = np.c_[np.column_stack(list(target.values())), np.eye(3)[net]]
    out = ar.fit(x, keys, truth, cv, np.arange(len(net)))
    raw = {task: {k: q[:, i] for k, q in out.items()} for i, task in enumerate(target)}
    margin = {k: q[:, -3:] / q[:, -3:].sum(1, keepdims=True) for k, q in out.items()}
    price = jo.table(cv, tables["stock"], net, target["win"], np.eye(3)[:, [0, 2]])
    raw["win"].update({"price_" + k: (v * price).sum(1) for k, v in margin.items()})
    raw["win"]["baseline"] = jo.table(cv, tables["stock"], np.zeros(len(net), int), target["win"], np.empty((1, 0)))[
        :, 0
    ]
    raw["margin"] = margin
    return raw


def observed(rows, z, frame, age, groups, target, raw):
    for mode, choose in (("all", np.ones(len(frame), bool)), ("first", np.zeros(len(frame), bool))):
        if mode == "first":
            choose[np.unique(z["r"], return_index=True)[1]] = True
        tasks = ("initiative", "pressure", "reply", "dead128", "down", "win", "burst_next")
        truth = np.column_stack([target[k] for k in tasks]).astype(float)
        base = np.column_stack([raw[k]["view"] for k in tasks])
        for name, mask in groups.items():
            keep = choose & mask
            n = keep.sum()
            if n < 12:
                continue
            sub = truth[keep]
            residual = sub - base[keep]
            ci = c.intervals(frame.loc[keep], np.ones(n), np.c_[sub, residual])
            for i, task in enumerate(tasks):
                rows.append(
                    dict(
                        age=age,
                        split="observed",
                        scope=mode,
                        task=task,
                        model=name,
                        n=n,
                        positive=sub[:, i].sum(),
                        forecast=base[keep, i].mean(),
                        observed=sub[:, i].mean(),
                        series_low=ci["series_low"][i],
                        series_high=ci["series_high"][i],
                        residual=residual[:, i].mean(),
                        res_low=ci["series_low"][len(tasks) + i],
                        res_high=ci["series_high"][len(tasks) + i],
                    )
                )


def alerts(rows, z, frame, age, target, groups, time_, raw):
    for task, name in (("initiative", "out"), ("pressure", "into"), ("dead128", "death")):
        for key in ("active", "current"):
            for cut in (0.2, 0.3, 0.4, 0.5):
                p = raw[task][key]
                ix = np.flatnonzero(p >= cut)
                ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
                if len(ix) < 8:
                    continue
                good = target[task][ix]
                ci = c.intervals(frame.iloc[ix], np.ones(len(ix)), good[:, None])
                rows.append(
                    dict(
                        age=age,
                        split="alert",
                        scope="first",
                        task=task,
                        model=key,
                        n=len(ix),
                        cut=cut,
                        positive=good.sum(),
                        miss=(~good).sum(),
                        observed=good.mean(),
                        forecast=p[ix].mean(),
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                        lead=np.median(time_[name][ix[good]]) / 64 if good.any() else None,
                    )
                )
    for name, ok in dict(push=target["initiative"], bad=target["pressure"], false_alarm=~target["pressure"]).items():
        task = "initiative" if name == "push" else "pressure"
        pick = np.flatnonzero(groups["fresh_fired"] & ok)
        if not len(pick):
            continue
        prob = raw[task]["active"]
        i = pick[prob[pick].argmax()]
        f = frame.iloc[i]
        print(
            "example",
            age,
            name,
            f.pair,
            f["map"],
            f["round"],
            z["t"][i],
            "slot",
            z["b"][i],
            "prob",
            round(prob[i], 3),
            "shots turn out in dead",
            *[round(time_[k][i], 2) for k in ("count", "angle", "out", "into", "death")],
            "won",
            target["win"][i],
        )


def by_enemy(z, lines, enemy, info, events, lag, base, target, timing):
    n = len(lag)
    b = z["b"]
    r = np.arange(n)
    a, ev = c.window(events, z["r"], z["t"], 64)
    _, tick, src, dst, gun, kind, hp = ev.T
    dt = tick - z["t"][a]
    valid = (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    truth = {}
    for name, actor, opponent, label in (("initiative", src, dst, "out"), ("pressure", dst, src, "into")):
        ok = valid & (actor == b[a]) & (dt == timing[label][a]) & target[name][a]
        hit = np.zeros((n, 10))
        hit[a[ok], opponent[ok]] = 1
        hit = hit / hit.sum(1, keepdims=True).clip(1)
        np.testing.assert_array_equal(hit.sum(1) > 0, target[name])
        assert (hit <= enemy).all()
        truth[name] = hit
    x = z["x"][:, -1]
    own = x[r, b, None]
    aim_ = aim(z, lines, enemy)
    current = w.h.face(x)
    past = current[base]
    near = np.exp(-c.norm(own[:, :, :3] - x[:, :, :3]) / 950)
    field = aim_["seen"]
    opposing = aim_["exposed"]
    peek = lines[r, b, :, 1:3].mean(2)
    threat = lines[r, :, b, 1:3].mean(2)

    def cast(val):
        return np.broadcast_to(val[:, None], near.shape)

    shots = cast(timing["count"])
    incoming = info["shot"]
    peer = c.rotate(z["live"])
    weapon = z["stats"]
    delay = np.maximum(
        np.nan_to_num(weapon[:, :, 3] / 2 - 64 * weapon[:, :, 0]), 64 * np.nan_to_num(weapon[:, :, 4] - weapon[:, :, 0])
    )
    ready = np.exp(-delay.clip(0, 128) / 12) * (x[:, :, 8] > 0) * (x[:, :, 13] == 0)

    def build(face, burst):
        e = j.e.angles(own, x, face[r, b, None])
        f = j.e.angles(x, own, face)
        lead = np.exp(-e / 10)
        rival = np.exp(-f / 10)
        own_aim = lead * near * (0.5 * field + 0.5 * peek)
        foe_aim = rival * near * (0.5 * opposing + 0.5 * threat)
        context = [
            near,
            lead,
            rival,
            field,
            opposing,
            peek,
            threat,
            own_aim,
            foe_aim,
            own_aim * (1 - foe_aim),
            foe_aim * (1 - own_aim),
            lead * field,
            rival * opposing,
            own_aim * (0.3 + 0.7 * ready[r, b, None]),
            foe_aim * (0.3 + 0.7 * ready),
            ready,
            cast(ready[r, b]),
            incoming,
            info["foot"],
            info["harm"],
            x[:, :, 5] / 100,
            cast(x[r, b, 5] / 100),
            cast(timing["angle"].clip(0, 90) / 90),
            cast(own_aim.max(1)) - own_aim,
            cast(foe_aim.max(1)) - foe_aim,
        ]
        if burst:
            context.extend(
                [
                    shots / 4,
                    shots > 0,
                    shots >= 2,
                    (shots > 0) * lead,
                    (shots > 0) * rival,
                    (shots > 0) * own_aim,
                    (shots > 0) * foe_aim,
                ]
            )
        return np.stack(context, axis=2)

    x1 = build(current, True)
    return truth, dict(duel=x1, passive=build(current, False), heading=build(past, True), swap=x1[r[:, None], peer])


def compete(raw, truth, features, enemy, cv):
    r, b = np.nonzero(enemy)
    x, keys = bu.shared({k: t[r, b] for k, t in features.items()}, np.empty((len(r), 0)))
    actual = np.column_stack([v[r, b] for v in truth.values()])
    out = ar.fit(x, keys, actual, cv, r)
    for code, val in out.items():
        p = np.zeros((*enemy.shape, 2))
        p[r, b] = val
        p /= p.sum((1, 2), keepdims=True).clip(1)
        for i, name in enumerate(truth):
            raw[name][code] = p[:, :, i].sum(1)
            raw.setdefault("slot_" + name, {})[code] = p[:, :, i]


def evaluate(pack, dest):
    born = time.monotonic()
    d, events = pack[:2]
    frame, z, y, info, lines, stock, pool, enemy, lag, base = positions(*pack)
    tables, targets, masks, timing = build(z, stock, pool, enemy, lag, base, info, y, lines, events)
    split_targets, pairs = by_enemy(z, lines, enemy, info, events, lag, base, targets, timing)
    records = []
    for age in DT[1:]:
        ix = lag == age
        data = frame.loc[ix].reset_index(drop=True)

        def cut(group, ix=ix):
            return {k: y[ix] for k, y in group.items()}

        episode = cut(z)
        target = cut(targets)
        features = cut(tables)
        groups = cut(masks)
        net = info["net"][ix]
        for s, cv in ar.groups(d, dict(r=episode["r"], frame=data)):
            raw = score(features, target, net, cv)
            compete(raw, cut(split_targets), cut(pairs), enemy[ix], cv)
            if s == "strict":
                observed(records, episode, data, age, groups, target, raw)
                alerts(records, episode, data, age, target, groups, cut(timing), raw)
            rows = []
            truth = dict(target, margin=np.eye(3)[net])
            truth.update({"slot_" + k: v[ix] for k, v in split_targets.items()})
            for task, pred in raw.items():
                main = ["active"]
                if task.startswith("slot_"):
                    main = ["duel"]
                if task in ("initiative", "pressure"):
                    main += ["duel"]
                if task == "win":
                    main = ["price_active"]
                keep = (
                    "opening",
                    "current",
                    "view",
                    "active",
                    "wrong",
                    "before",
                    "rhythm",
                    "plain",
                    "duel",
                    "heading",
                    "swap",
                    "passive",
                    "price_active",
                    "price_current",
                    "baseline",
                )
                c.assess(rows, episode, data, s, task, truth[task], {k: v for k, v in pred.items() if k in keep}, main)
            for row in rows:
                row["age"] = age
            records.extend(rows)
            print(
                age,
                s,
                round(time.monotonic() - born, 1),
                {
                    k: round(float(((raw[k]["active"] - target[k]) ** 2).mean()), 6)
                    for k in ("initiative", "pressure", "reply", "dead128", "win")
                },
            )
    tab = pd.DataFrame(records)
    assert not tab.duplicated(["age", "split", "scope", "task", "model", "ref", "cut"]).any()
    tab.to_csv(dest, index=False, float_format="%.9f")
    print(len(tab), round(time.monotonic() - born, 1))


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
