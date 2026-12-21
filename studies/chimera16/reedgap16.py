"""What precedes and follows sampled C4 input gaps in development?

Quay marks a first run by two consecutive 8-tick samples in the next
five seconds. Both require FIRE or USE with C4 selected, alive and
in-zone. Trace that run on the same player through +640 ticks or the
round or first plant boundary. Let L be its final active sample. A
personal completion by L+32, a preplant death by L+16, or an early
round end take precedence over a live gap. A gap requires two missing
input samples L+8 and L+16, alive at both and plant and end later than
L+32. A single missing sample followed by resumption is a blip. Age is
sampled duration from first to last held tick. Original gap matches
Quay's tighter +320-tick follow-up. Idle vs active describes the input
at the forecast pause. The active sample often overlaps an idle run
from the previous clock. Never pool their denominators.

Summary counts presence of exact logged events. Prior means L−63..−32,
lead L−31..0, between L+1..8 (ambiguous transition), post L+9..72.
Events before plant only, so observation ends earlier on completion.
Hurt is positive HP damage, gunhurt is opposing firearm damage and fire
is a firearm discharge. Missing step channels are excluded for steps.
Follow separates in-zone selected, unselected and outside at L+8.
Intact means no personal HP damage from L−63 through L+16. Resume
requires a new two-sample run starting by L+128. Fire and reply require
personal firearm discharge and outgoing gun damage respectively from
L+9..136. Early fire ends at L+72. Early death is preplant through
L+136. Complete counts a personal plant by L+320, ever until round end.
Intervening death or terminal events count as failures. Contrasts are
unselected minus selected. No assumption of a swap to a particular gun.

For each idle gap, compare at identical age to up to three still-active
runs in different rounds of the same series, requiring continuation
through L+16 and no plant or round end through L+32. Prefer same demo
and similar clock, team sizes and HP at run onset. Control reuse stays
within series. Pair rate is case mean and reference is mean of matched
means. Delta compares lead to prior. Near means L−15..0. View geometry
at L and L−32 uses static head and body rays, 50 degree half-angle,
smoke ellipsoid and a changed flash-duration proxy. Visible is outward,
exposed is reverse, aimed is incoming within 12 degrees, only_peer
requires another ally with a potential view and none for the operator.
Step messages are global emissions. Neither awareness nor attempted
plant cancellation is established. These retrospective comparisons are
not forecasts or causal estimates. Bootstrap intervals resample series
with matched groups fixed. Outcomes can recur across several clocks.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from focalcover16 import cast
from gaplivecache16 import FIELDS, DemoParser, sources
from groveview16 import clock
from history16 import OUT, development
from passagegrid16 import read
from quayread16 import path
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds, obscured


def runs(d):
    t = read()
    with np.load(OUT / "quaygrid-local.npz") as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        take = f["entry"]
        q = {k: f[k][take] for k in ("r", "active", "first", "who", "stop", "released", "died", "delay")}
    r = q["r"]
    frame = d.iloc[r].reset_index(drop=True)
    first = q["first"]
    who = q["who"]
    n = len(r)
    u = np.arange(n)
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    starts = np.full(group.max() + 1, len(d))
    np.minimum.at(starts, group, np.arange(len(d)))
    now = clock(d)
    events = np.load(OUT / "popfire-local.npz")["events"]
    plant = q["delay"]
    end = t["remaining"][take]
    tick = now[r]
    marks = np.load(OUT / "objective-labels-local.npy")[:, :, 0]
    row, slot = np.where(marks > 0)
    planter = np.full(len(starts), -1)
    done = np.full(len(starts), np.inf)
    planter[group[row]] = slot
    done[group[row]] = now[row] + marks[row, slot]
    np.testing.assert_array_equal(done[group[r]] - tick, plant)
    by = planter[group[r]]
    future = np.zeros((n, 80, 10, 5), dtype=np.uint8)
    present = np.zeros((n, 10, 5), dtype=np.uint8)
    count = np.zeros(n, int)
    for k in range(83):
        with np.load(path(k)) as f:
            ix = np.flatnonzero(np.isin(f["r"], r))
            keep = np.searchsorted(r, f["r"][ix])
            np.testing.assert_array_equal(r[keep], f["r"][ix])
            count[keep] += 1
            future[keep] = f["future"][ix]
            present[keep] = f["past"][ix, -1]
    assert (count == 1).all()

    def signal(x):
        return (x[..., 0] > 0) & (x[..., 1] > 0) & x[..., 2:4].any(-1) & (x[..., 4] > 0)

    assert np.array_equal(q["active"], signal(present).any(1))
    go = signal(future[u, :, who])
    stamps = np.arange(8, 641, 8)
    go &= (stamps[None, :] < end[:, None]) & (stamps[None, :] < plant[:, None])
    assert go[u, first // 8 - 1].all() and go[u, first // 8].all()
    stop = np.where(~go & (stamps[None, :] > first[:, None]), stamps[None, :], 999).min(1)
    np.testing.assert_array_equal(np.where(stop <= 320, stop, 999), q["stop"])
    assert (stop <= 632).all()
    last = stop - 8
    age = last - first
    health = future[u, :, who, 4]
    gap_hp = health[u, stop // 8 - 1]
    both = (gap_hp > 0) & (health[u, stop // 8] > 0)
    blip = go[u, stop // 8]
    # Strictly after last sampled active tick. Classify deaths separately.
    bank = []
    death = np.full(n, 99999)
    for p, (key, actor) in enumerate(zip(starts[group[r]], who, strict=True)):
        lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
        _, time, a, b, gun, kind, dmg = events[lo:hi].T
        dt = time - tick[p]
        assert (dt <= end[p]).all()
        opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        hit = (kind == 0) & (dmg > 0)
        gunhit = hit & opp & (gun == 1)
        shot = (kind == 2) & (gun == 1)
        down = kind == 1
        peer = (b >= 0) & (b < 5) & (b != actor)
        friend = (a >= 0) & (a < 5) & (a != actor)
        src = dt[down & (b == actor)]
        if len(src):
            death[p] = src[0]
        masks = dict(
            fire=shot & (a == actor),
            hurt=hit & (b == actor),
            gunhurt=gunhit & (b == actor),
            killshot=gunhit & (a == actor),
            death=down & (b == actor),
            ally_fire=shot & friend,
            ally_hurt=hit & peer,
            ally_gunhurt=gunhit & peer,
            ally_down=down & peer,
            ally_out=gunhit & friend,
            ct_fire=shot & (a >= 5),
            ct_down=down & (b >= 5),
            ct_step=(kind == 3) & (a >= 5),
            ally_step=(kind == 3) & friend,
            step=(kind == 3) & (a == actor),
        )
        bank.append({name: dt[mask] for name, mask in masks.items()})
    assert np.all(death > last)
    personal = (by == who) & (plant <= last + 32)
    down = (death <= last + 16) & (death < plant)
    alive = both & ~blip & (plant > last + 32) & (end > last + 32) & ~down
    np.testing.assert_array_equal(alive & (stop <= 312), q["released"])
    status = np.select(
        [personal, down, alive, blip, end <= last + 32], ["plant", "death", "gap", "blip", "end"], default="other"
    )
    assert not (personal & down).any()
    q.update(
        status=status,
        age=age,
        death=death,
        last=last,
        end=end,
        by=by,
        plant=plant,
        tick=tick,
        sound=np.load(OUT / "demosound-local.npz")["available"][r],
        group=group[r],
        go=go,
        hp=health,
        zone=future[u, :, who, 1],
        draw=future[u, :, who, 0],
        hp_all=future[:, :, :, 4],
        continued=(first == 8) & signal(present)[u, who],
    )
    return frame, q, bank


def bouts(frame, q, bank):
    n = len(frame)
    rows = np.arange(n)
    last = q["last"]
    actor = q["who"]
    take = last // 8 - 1
    assert (q["hp"][rows, take] > 0).all()
    tick = np.arange(8, 641, 8)
    restart = np.where(q["go"][:, :-1] & q["go"][:, 1:] & (tick[None, :-1] > last[:, None]), tick[None, :-1], 9999).min(
        1
    )
    later = (q["plant"] <= last + 320) & (q["by"] == actor)
    resume = (restart <= last + 128) & (last <= 504)
    events = []
    for i, record in enumerate(bank):
        t = last[i]
        outcome = q["status"][i]
        right = min(q["plant"][i], q["end"][i] + 1)

        def hit(name, lo, hi, record=record, t=t, right=right):
            vals = record[name]
            return np.any((vals >= t + lo) & (vals <= t + hi) & (vals < right))

        fire = record["fire"]
        shot = fire[(fire > t + 8) & (fire < right)]
        dt = shot.min() - t if len(shot) else 9999
        harm = hit("hurt", -63, 16)
        info = dict(
            id=i,
            active=q["active"][i],
            status=outcome,
            series=frame.series.iloc[i],
            group=q["group"][i],
            gap5=q["released"][i],
            ct_sound=q["sound"][i],
            duration=q["age"][i],
            last=t,
            hp=q["hp"][i, take[i]],
            draw=q["draw"][i, take[i] + 1],
            zone=q["zone"][i, take[i] + 1],
            intact=not harm,
            resume=resume[i],
            complete=later[i],
            any_plant=(q["plant"][i] <= t + 320),
            early_fire=dt <= 72,
            fire=dt <= 136,
            first_fire=dt,
            first_resume=restart[i] - t,
            before_restart=(dt <= 136) & (dt <= restart[i] - t),
            early_death=(q["death"][i] <= t + 136) & (q["death"][i] < q["plant"][i]),
            reply=hit("killshot", 9, 136),
            won=frame.win.iloc[i],
        )
        for name in record:
            info[name + "_prior"] = hit(name, -63, -32)
            info[name + "_lead"] = hit(name, -31, 0)
            info[name + "_between"] = hit(name, 1, 8)
            info[name + "_post"] = hit(name, 9, 72)
        events.append(info)
    units = pd.DataFrame(events)
    units["draw_release"] = (units["zone"] == 1) & (units["draw"] == 1)
    units["switch"] = (units["zone"] == 1) & (units["draw"] == 0)
    units["left_zone"] = units["zone"] == 0
    return units


def controls(frame, q, units, bank):
    # Other idle clocks in distinct rounds of the same series. Reuse is
    # allowed only within a series. Compare at equal elapsed sample age.
    # Run must still be active 16 ticks later. Match on pre-run states.
    series = frame.series.to_numpy()
    demos = frame.demo.to_numpy()
    base = q["first"] // 8 - 1
    u = np.arange(len(frame))
    start_hp = q["hp_all"][u, base]
    team = (start_hp > 0).reshape(-1, 2, 5).sum(2)
    own = start_hp[u, q["who"]]
    stamp = frame.seconds.to_numpy() + q["first"] / 64
    rows = []
    for c in np.flatnonzero((~q["active"]) & (q["status"] == "gap")):
        candidates = (series == series[c]) & (~q["active"]) & (q["group"] != q["group"][c])
        anchor = q["first"] + q["age"][c]
        keep = candidates & (q["last"] >= anchor + 16) & (q["end"] > anchor + 32) & (q["plant"] > anchor + 32)
        ids = np.flatnonzero(keep)
        if len(ids) == 0:
            continue
        cost = (
            abs(stamp - stamp[c]) / 20 + abs(team - team[c]).sum(1) + abs(own - own[c]) / 75 + 2 * (demos != demos[c])
        )
        ids = ids[np.argsort(cost[ids], kind="stable")[:3]]
        for row in np.r_[c, ids]:
            lag = anchor[row]
            item = dict(
                case=c,
                idx=row,
                ref=row != c,
                series=series[c],
                cost=cost[row],
                different=demos[row] != demos[c],
                age=q["age"][c],
                clock=stamp[row],
                ts=team[row, 0],
                cts=team[row, 1],
                hp=own[row],
            )
            for name, v in bank[row].items():
                if name in ("fire", "killshot", "death"):
                    continue
                t = v - lag
                for label, lo, hi in (("prior", -63, -32), ("lead", -31, 0), ("near", -15, 0), ("between", 1, 8)):
                    item[name + "_" + label] = float(np.any((t >= lo) & (t <= hi)))
                item[name + "_delta"] = item[name + "_lead"] - item[name + "_prior"]
            rows.append(item)
    result = pd.DataFrame(rows)
    return result


def exposure(frame, q, pairs):
    # Matched clocks only. No view information is used to choose matches.
    row = pairs.idx.to_numpy()
    actor = q["who"][row]
    delay = q["first"][row] + pairs.age.to_numpy()
    tick = q["tick"][row] + delay
    f = frame.iloc[row].reset_index(drop=True).copy()
    start = tick - delay - f.seconds.to_numpy(int) * 64
    f["seconds"] = f.seconds + delay / 64
    slots = np.arange(len(row))
    offsets = np.array([-96, -64, -56, -48, -40, -32, -24, -16, -8, 0])
    times = tick[:, None] + offsets
    x = np.zeros((len(row), len(offsets), 10, len(FIELDS)), "f")
    keys = f.series.astype(str) + "/" + f.demo
    paths = {k: p for p, k in sources() if k in set(keys)}
    for n, (key, sub) in enumerate(f.groupby(keys).indices.items()):
        parser = DemoParser(str(paths[key]))
        tab = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[start[sub], times[sub].ravel()]).tolist())
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for s in np.unique(start[sub]):
            roster = tab.loc[s]
            order = [
                j for team in (2, 3) for j in sorted(roster.index[(roster.team_num == team) & (roster.health > 0)])
            ]
            assert len(order) == 10
            ids = sub[start[sub] == s]
            rec = tab.reindex(pd.MultiIndex.from_product([times[ids].ravel(), order]))
            x[ids] = rec[FIELDS].fillna(0).to_numpy("f").reshape(len(ids), len(offsets), 10, -1)
        if n % 15 == 0:
            print("geometry", n, len(paths), flush=True)
    np.testing.assert_array_equal(q["hp_all"][row, delay // 8 - 1], x[:, -1, :, 5])
    live = x[:, -1, :, 5] > 0
    assert live[slots, actor].all()
    results = []
    for age in (32, 0):
        stage = f.copy()
        stage["seconds"] -= age / 64
        bank = clouds(stage)
        idx = np.searchsorted(offsets, -age)
        pose = x[:, idx]
        valid = pose[:, :, 5] > 0
        blind = np.logical_or.reduce(
            [
                (pose[:, :, 14] != x[:, k, :, 14]) & (pose[:, :, 14] > (-age - dt) / 64)
                for k, dt in enumerate(offsets)
                if -age - 64 <= dt < -age
            ]
        )
        aim = degrees(pose)
        seen = np.zeros((len(row), 10, 10), bool)
        for m, ids in f.groupby("map").indices.items():
            scene = rtcore_scene.EmbreeScene()
            tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
            mesh = TriangleMesh(scene, tri)
            loc, i, j = np.where(
                valid[ids, :, None]
                & valid[ids, None, :]
                & ((np.arange(10)[:, None] // 5) != (np.arange(10)[None, :] // 5))
            )
            r = ids[loc]
            a, b = pose[r, i], pose[r, j]
            eye = a[:, :3].copy()
            eye[:, 2] += 64 - 18 * a[:, 11]
            body = b[:, :3].copy()
            body[:, 2] += 45 - 14 * b[:, 11]
            seen[r, i, j] = cast(scene, a, b).any(1) & ~obscured(bank, r, eye, body)
            del mesh, scene, tri
        may = seen & ~blind[:, :, None] & (aim <= 50)
        own = may[slots, actor]
        them = may[slots, :, actor]
        peer = may & ((np.arange(10) < 5) & (np.arange(10) != actor[:, None]))[:, :, None]
        enemy = (np.arange(10) >= 5) & valid
        close = np.linalg.norm(pose[:, :, :3] - pose[slots, actor, None, :3], axis=2)
        info = dict(
            visible=own.any(1),
            exposed=them.any(1),
            line=seen[slots, actor].any(1),
            teammate_view=peer.any((1, 2)),
            only_peer=peer.any((1, 2)) & ~own.any(1),
            near_ct=(enemy & (close < 900)).any(1),
            aimed=(them & (aim[slots, :, actor] < 12)).any(1),
        )
        results.append(info)
    for key in results[0]:
        pairs[key + "_old"] = results[0][key].astype(float)
        pairs[key + "_now"] = results[1][key].astype(float)
        pairs[key + "_new"] = (results[1][key] & ~results[0][key]).astype(float)


def paired(frame, units, pairs):
    rows = []
    code = pairs[~pairs.ref].set_index("case").sort_index()
    reference = pairs[pairs.ref].groupby("case").mean()
    assert np.array_equal(code.index, reference.index)
    for group, flag in (
        ("all", np.ones(len(code), bool)),
        ("unselected", units.switch.to_numpy()[code.index]),
        ("selected", units.draw_release.to_numpy()[code.index]),
        ("long", code.age.to_numpy() >= 32),
        ("original", units.gap5.to_numpy()[code.index]),
        ("stable_hp", units.intact.to_numpy()[code.index]),
    ):
        for sound in (False, True):
            col = [
                c
                for c in code.columns
                if c not in ("ref", "idx", "series", "cost", "different", "age") and ("step" in c) == sound
            ]
            eligible = flag.copy()
            if sound:
                audible = units.ct_sound.to_numpy()[pairs.idx]
                eligible &= pairs.assign(valid=audible).groupby("case").valid.all().to_numpy()
            ids = np.flatnonzero(eligible)
            case = code.iloc[ids][col].to_numpy(float)
            ref = reference.iloc[ids][col].to_numpy(float)
            cluster = pd.factorize(code.series.to_numpy()[ids])[0]
            count = np.bincount(cluster)
            resample = np.random.default_rng(16).multinomial(len(count), np.full(len(count), 1 / len(count)), size=5000)
            delta = case - ref
            pool = np.zeros((len(count), len(col)))
            np.add.at(pool, cluster, delta)
            ci = np.quantile(resample @ pool / (resample @ count)[:, None], [0.025, 0.975], axis=0)
            for j, name in enumerate(col):
                if group != "all" and name not in (
                    "ct_fire_lead",
                    "ct_fire_delta",
                    "ally_down_lead",
                    "ally_gunhurt_lead",
                    "ally_fire_lead",
                    "ct_step_lead",
                    "visible_now",
                    "exposed_now",
                    "only_peer_now",
                    "aimed_now",
                ):
                    continue
                rows.append(
                    dict(
                        section="paired",
                        scope=group,
                        measure=name,
                        n=len(ids),
                        series=len(count),
                        rate=case[:, j].mean(),
                        reference=ref[:, j].mean(),
                        gap=delta[:, j].mean(),
                        low=ci[0, j],
                        high=ci[1, j],
                    )
                )
    return rows


def report(frame, q, b, units, pairs):
    rows = paired(frame, units, pairs)
    for label, mask in [("idle", ~units.active), ("active", units.active)]:
        for status, t in units.loc[mask].groupby("status"):
            out = dict(
                section="summary",
                scope=label,
                measure=status,
                n=len(t),
                series=t.series.nunique(),
                rounds=t.group.nunique(),
                won=t.won.sum(),
                age=t.duration.median(),
                original_gap=t.gap5.sum(),
                continued=q["continued"][t.index].sum(),
            )
            for key in (
                "hurt",
                "gunhurt",
                "ally_down",
                "ally_fire",
                "ally_gunhurt",
                "ct_fire",
                "step",
                "ct_step",
                "fire",
                "death",
            ):
                for suffix in ("prior", "lead", "between", "post"):
                    if "step" in key:
                        out["sound_n"] = t.ct_sound.sum()
                        out[key + "_" + suffix] = t.loc[t.ct_sound, key + "_" + suffix].sum()
                    else:
                        out[key + "_" + suffix] = t[key + "_" + suffix].sum()
            rows.append(out)
        gaps = units.loc[mask & (units.status == "gap")]
        assert (gaps["last"] <= 504).all()
        for name, t in (
            ("all", gaps),
            ("selected", gaps[gaps.draw_release]),
            ("unselected", gaps[gaps.switch]),
            ("outside", gaps[gaps.left_zone]),
            ("under_fire", gaps[gaps.ct_fire_lead]),
            ("quiet", gaps[~gaps.ct_fire_lead]),
            ("loss", gaps[gaps.ally_down_lead]),
        ):
            if t.empty:
                continue
            out = dict(
                section="follow",
                scope=label,
                measure=name,
                n=len(t),
                series=t.series.nunique(),
                rounds=t.group.nunique(),
                age=t.duration.median(),
                original_gap=t.gap5.sum(),
                ever=(q["by"][t.index] == q["who"][t.index]).sum(),
                team_ever=np.isfinite(q["plant"][t.index]).sum(),
            )
            for k in (
                "won",
                "intact",
                "complete",
                "early_fire",
                "fire",
                "early_death",
                "reply",
                "before_restart",
                "resume",
                "ally_down_lead",
                "ct_fire_lead",
                "ally_fire_lead",
                "hurt_lead",
            ):
                out[k] = t[k].sum()
            rows.append(out)
    # Clustered differences between the first missing sample's two in-zone states.
    g = units[(~units.active) & (units.status == "gap") & ~units.left_zone]
    group = pd.factorize(g.series)[0]
    n = group.max() + 1
    counts = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
    for measure in ("resume", "fire", "reply", "won", "complete", "early_death", "ct_fire_lead"):
        samples = []
        means = []
        for take in (g.switch.to_numpy(), g.draw_release.to_numpy()):
            mass = np.bincount(group[take], minlength=n)
            val = np.bincount(group[take], g[measure].to_numpy()[take], minlength=n)
            samples.append((counts @ val) / (counts @ mass))
            means.append(val.sum() / mass.sum())
        lo, hi = np.quantile(samples[0] - samples[1], [0.025, 0.975])
        rows.append(
            dict(
                section="contrast",
                scope="idle",
                measure=measure,
                n=len(group),
                series=n,
                rate=means[0],
                reference=means[1],
                gap=means[0] - means[1],
                low=lo,
                high=hi,
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "reedgap.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "all")
            & table.measure.isin(
                [
                    "ct_fire_lead",
                    "ct_fire_delta",
                    "ct_step_lead",
                    "visible_now",
                    "exposed_now",
                    "only_peer_now",
                    "ally_down_lead",
                    "ally_gunhurt_lead",
                    "ally_fire_lead",
                    "aimed_now",
                ]
            )
            | (table.section == "contrast"),
            ["measure", "n", "rate", "reference", "gap", "low", "high"],
        ]
        .round(4)
        .to_string(index=False)
    )
    for mask in (units.ally_down_lead & units.reply, units.resume & units.complete, units.switch & units.early_death):
        ids = units[(units.status == "gap") & ~units.active & mask]
        if ids.empty:
            continue
        i = ids.index[0]
        t = q["last"][i]
        print(
            frame.iloc[i][["series", "demo", "round"]].to_dict(),
            q["who"][i],
            q["tick"][i],
            q["first"][i],
            t,
            q["plant"][i],
            units.switch.iloc[i],
            units.first_resume.iloc[i],
            {
                k: (v[(v >= t - 32) & (v <= t + 136)] - t).tolist()
                for k, v in b[i].items()
                if k in ("fire", "ally_down", "hurt", "death", "killshot", "ct_fire")
            },
            flush=True,
        )


def main():
    f, q, b = runs(development()[0])
    a = bouts(f, q, b)
    m = controls(f, q, a, b)
    exposure(f, q, m)
    report(f, q, b, a, m)


if __name__ == "__main__":
    main()
