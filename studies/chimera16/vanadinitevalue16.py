"""Vanadinite. Is a teammate already hurting the trader's blocked rival?

Development-only Pyromorphite half-second competing first events. Preserve
its overlapping queries and exact labels. For each rival, use the living
teammates of the trader, excluding the trader. A helper is aligned if
at least one of four static body rays clears and aim error is below five
degrees. A new alignment was absent at both earlier samples (8 and 16
ticks). A new turn additionally requires at least three degrees of
rotation toward the current bearing from 16 ticks ago. A persistent
alignment was present at one or both previous samples. A mixed case counts
as persistent in summaries. Clear and aim do not establish perception,
intent or whom the player was aiming at.

Recent damage means any health damage from a teammate of the trader
to that rival over the 32 ticks ending at the query. Include dead helpers
in damage history. For ongoing, the currently aligned helper caused it.
A quiet rival has no such teammate damage in 32 ticks. Untouched excludes
any such earlier damage this round. Smoke uses a fixed ellipsoid and
flash uses changes in the demo duration field. No hearing claim.
First keeps the first blocked reading per trade and rival.

History omits the teammate outgoing damage decay but retains current HP,
damage against teammates, geometry, direct damage and aim momentum.
Threat restores Pyromorphite's complete history and exposure. Damage
contains detailed injury clocks but no incoming rival aim. Present adds
contemporary helper exposure and shot clocks. Motion adds the alignment
transition, with time-shifted and rotated source alternatives. Use the
same foldwise ridge, clipping and proportional normalization as
Pyromorphite. No-damage refits exclude all recently damaged rivals from
training. Series intervals hold forecasts fixed. Descriptive win rates
are not causal. Two evaluations share a single in-memory demo scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyromorphitevalue16 as p
from pyromorphitevalue16 import a, ar, bu, c, j, m, q, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-vanadinitevalue.csv"
REPORT = q.OUT / "vanadinitevalue.csv"


def matrix(frame, z, bank):
    # One shared ray cast per sampled player direction, including earlier poses.
    full = bank[0]
    n = full.shape[1]
    step = np.arange(12, 25)
    maps = np.empty(n, object)
    maps[z["event"]] = frame["map"].to_numpy()
    pose = full[step].reshape(-1, 10, full.shape[-1])
    index = (z["step"] - 12) * n + z["event"]
    live = pose[:, :, 5] > 0
    rival = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (rival[:, None] != rival)
    g = np.zeros((len(pose), 10, 10, 5), "f")
    for name in frame["map"].unique():
        take = np.flatnonzero(np.tile(maps, len(step)) == name)
        rr, src, dst = np.nonzero(valid[take])
        ix = take[rr]
        u, v = pose[ix, src], pose[ix, dst]
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = q.rtcore_scene.EmbreeScene()
        mesh = q.TriangleMesh(scene, tri)
        line = q.cast(scene, u, v).mean(1)
        del mesh, scene, tri
        err = j.e.angles(u, v, w.h.face(u))
        mutual = j.e.angles(v, u, w.h.face(v))
        sharp = np.exp(-err / 8)
        g[ix, src, dst] = np.c_[line, sharp, line * sharp, (line > 0) & (err < 5), line * np.exp(-mutual / 8)]
    exposed = np.concatenate([g[index].max(1), g[index, :, :, 0:1].sum(1)], 2)
    return g, pose, index, n, exposed


def damage(z, events):
    ids, ev = c.window(events, z["r"], z["t"] - 65536, 65536)
    _, tick, src, dst, gun, kind, hp = ev.T
    age = z["t"][ids] - tick
    keep = (kind == 0) & (src >= 0) & (dst >= 0) & (hp > 0) & (src // 5 != dst // 5)
    keep &= (src // 5 == z["b"][ids] // 5) & (src != z["b"][ids])
    where = ids[keep], src[keep], dst[keep]
    recent = np.full((len(z["r"]), 10, 10), 999999)
    np.minimum.at(recent, where, age[keep])
    count = np.zeros_like(recent)
    np.add.at(count, where, (age[keep] < 32) & (gun[keep] == 1))
    ids, ev = c.window(events, z["r"], z["t"], 32)
    _, tick, src, dst, gun, kind, hp = ev.T
    killers = np.full((len(z["r"]), 10), -1)
    kill = (kind == 1) & (src >= 0) & (dst >= 0)
    killers[ids[kill], dst[kill]] = src[kill]
    return recent, count, killers


def align(frame, z, bank, events, r, b, features, sets):
    g, pose, index, n, exposed = matrix(frame, z, bank)
    age, count, killers = damage(z, events)
    ix = np.arange(len(r))
    hero = z["b"][r]
    at = index[r]
    helper = np.arange(10)[None, :]
    valid = (helper // 5 == hero[:, None] // 5) & (helper != hero[:, None]) & (pose[at, :, 5] > 0)
    last = age[r, :, b]
    recent = last.min(1) < 32
    h = last < 32
    shot = m.emissions(z, events)[0][r]
    active = shot <= 16
    phases = g[at[:, None] - np.arange(5)[None, :] * n, :, b[:, None]]
    assert phases.shape == (len(r), 5, 10, 5)
    aligned = phases[:, :, :, 3].astype(bool) & valid[:, None, :]
    now = aligned[:, 0]
    held = now & aligned[:, 1:3].any(1)
    seen = q.clouds(frame)
    i, k = np.nonzero(now)
    u = pose[at[i], k]
    v = pose[at[i], b[i]]
    torso = v[:, :3].copy()
    torso[:, 2] += 45 - 14 * v[:, 11]
    veil = q.obscured(seen, r[i], w.h.eye(u), torso)
    flash = (u[:, 14] > 0.125) & (u[:, 14] != pose[at[i] - n, k, 14])
    clear = np.zeros_like(now)
    clear[i, k] = ~veil & ~flash
    # Rotate live teammate histories while preserving current aim and rival.
    peer = np.broadcast_to(helper, valid.shape).copy()
    rr, kk = np.nonzero(valid)
    next_id = np.roll(kk, -1)
    end = rr != np.roll(rr, -1)
    next_id[end] = kk[np.r_[True, rr[1:] != rr[:-1]]]
    peer[rr, kk] = next_id

    def anymax(x):
        return x.max(1)

    def sequence(offset, wrong=False):
        rot = peer if wrong else np.broadcast_to(helper, valid.shape)
        nowx = at - offset * n
        current = aligned[:, offset]
        prior = aligned[:, offset + 1 : offset + 3].any(1)[ix[:, None], rot]
        strength = phases[:, offset + 1 : offset + 3, :, 2].max(1)[ix[:, None], rot]
        u = pose[nowx]
        v = pose[nowx, b, None]
        old = pose[nowx[:, None] - 2 * n, rot]
        then = w.h.face(old)
        err = j.e.angles(u, v, w.h.face(u))
        gain = j.e.angles(u, v, then) - err
        gained = current & ~prior
        turn = gained & (gain >= 3)
        held = current & prior
        fresh = turn & ~h
        return np.c_[
            anymax(gained),
            anymax(turn),
            anymax(held),
            anymax(fresh),
            anymax(held & h),
            anymax(gained & active),
            anymax(strength * valid),
            anymax(strength * current),
            anymax(current * np.clip(gain / 12, 0, 1)),
        ], turn

    motion, turn = sequence(0)
    older, _ = sequence(2)
    wrong, _ = sequence(0, True)
    # Remove just outgoing support in the Mimetite history block.
    base = features["history"].copy()
    base[:, -3] = 0
    base = np.c_[base, exposed[r, hero]]
    injury = np.c_[
        features["history"][:, -3],
        recent,
        last.min(1) < 8,
        last.min(1) == 0,
        np.exp(-last.min(1) / 8),
        np.minimum(count[r, :, b].sum(1), 4) / 3,
        anymax(h & valid),
    ]
    aim = exposed[r, b]
    status = np.c_[
        anymax(now & h),
        anymax(now & active),
        anymax(now & ~active),
        anymax(clear),
        anymax(clear & h),
        anymax(now * np.exp(-shot / 8)),
        anymax(now * np.exp(-last / 8)),
        anymax(now * phases[:, 0, :, 2]),
        anymax((phases[:, 0, :, 0] > 0) & valid & active),
    ]
    threat = np.c_[features["history"], exposed[r, hero], aim]
    present = np.c_[base, injury, aim, status]
    data = dict(
        history=base,
        damage=np.c_[base, injury],
        aim=np.c_[base, aim],
        threat=threat,
        both=np.c_[base, injury, aim],
        present=present,
        motion=np.c_[present, motion],
        earlier=np.c_[present, older],
        wrong=np.c_[present, wrong],
    )
    on = now.any(1)
    acquired = on & ~held.any(1)
    quiet = ~recent
    clean = last.min(1) == 999999
    sets.update(
        quiet32=quiet,
        untouched=clean,
        recent=recent,
        aligned=on,
        off=~on,
        hit_on=recent & on,
        hit_off=recent & ~on,
        ongoing=(now & h).any(1),
        untouched_on=clean & on,
        quiet_on=quiet & on,
        quiet_off=quiet & ~on,
        quiet_new=quiet & acquired,
        quiet_held=quiet & held.any(1),
        quiet_turn=quiet & acquired & turn.any(1),
        quiet_angle=quiet & acquired & ~turn.any(1),
        quiet_new_clear=quiet & acquired & clear.any(1),
        quiet_new_silent=quiet & acquired & ~(now & active).any(1),
        untouched_new=clean & acquired,
        multiple_helpers=valid.sum(1) > 1,
        quiet_first=quiet & sets["first"],
        exclude_tick=last.min(1) >= 1,
    )
    support = dict(now=now, turn=turn, held=held, age=last, shot=shot, clear=clear, killer=killers[r, b])
    return data, support


def observations(out, frame, z, r, b, y, dt, sets, support, raw):
    win = frame.win.to_numpy() == (z["b"][r] < 5)
    death = y[:, 3].astype(bool)
    kill = support["killer"][:, None] == np.arange(10)
    linked = death & (kill & support["now"]).any(1)
    turner = death & (kill & support["turn"]).any(1)
    for name in (
        "all",
        "first",
        "quiet_first",
        "recent",
        "quiet32",
        "untouched",
        "aligned",
        "off",
        "hit_on",
        "hit_off",
        "ongoing",
        "quiet_on",
        "quiet_off",
        "untouched_on",
        "quiet_new",
        "quiet_held",
        "quiet_turn",
        "quiet_angle",
        "quiet_new_clear",
        "quiet_new_silent",
        "untouched_new",
    ):
        ids = np.flatnonzero(sets[name])
        yes = ids[death[ids]]
        sub = frame.iloc[ids]
        table = np.c_[y[:, 3], y[:, 2], y[:, 1], win, linked, turner][ids]
        ci = c.intervals(sub, np.ones(len(ids)), table)
        for i, key in enumerate(("rival", "open", "turn", "win", "aligned_kill", "turn_kill")):
            out.append(
                dict(
                    split="observed",
                    scope=name,
                    task=key,
                    model="motion",
                    n=len(ids),
                    positive=table[:, i].sum(),
                    observed=table[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                    series_n=ci["series_n"][i],
                    forecast=raw["motion"][ids, 3].mean() if not i else None,
                    present=raw["present"][ids, 3].mean() if not i else None,
                    lead=np.median(dt[yes]) / 64 if len(yes) and not i else None,
                )
            )
    for name, alt in (
        ("quiet_new", "quiet_held"),
        ("ongoing", "quiet_on"),
        ("quiet_on", "quiet_off"),
        ("quiet_turn", "quiet_angle"),
    ):
        # Shared resamples preserve dependence of the two observed rates.
        code = pd.factorize(frame.series)[0]
        n = code.max() + 1
        draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)

        def proportion(mask, draws=draws, code=code, n=n):
            den = draws @ np.bincount(code, mask, minlength=n)
            num = draws @ np.bincount(code, mask & death, minlength=n)
            return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

        low, high = np.nanquantile(proportion(sets[name]) - proportion(sets[alt]), [0.025, 0.975])
        out.append(
            dict(
                split="contrast",
                scope=name,
                task="rival",
                model="observed",
                ref=alt,
                n=sets[name].sum(),
                gain=death[sets[name]].mean() - death[sets[alt]].mean(),
                series_low=low,
                series_high=high,
            )
        )
    for name in ("ongoing", "quiet_new", "quiet_turn", "untouched_new"):
        for success in (True, False):
            choose = sets[name] & (linked if success else y[:, 2].astype(bool))
            if name == "quiet_turn" and success:
                choose &= turner
            ids = np.flatnonzero(choose)
            if not len(ids):
                continue
            k = ids[raw["motion"][ids, 3].argmax()]
            f = frame.iloc[k]
            aligned = np.flatnonzero(support["now"][k])
            print(
                "case",
                name,
                f.pair,
                f["map"],
                f["round"],
                "tick",
                z["t"][r[k]],
                "trader opponent",
                z["b"][r[k]],
                b[k],
                "helper",
                aligned,
                "age",
                support["age"][k, aligned],
                "shot",
                support["shot"][k, aligned],
                "turn",
                support["turn"][k, aligned],
                "clear",
                support["clear"][k, aligned],
                "cause",
                p.CATEGORIES[y[k].argmax()],
                "dt",
                dt[k],
                "killer",
                support["killer"][k],
                "win",
                int(win[k]),
                "probs",
                np.round([raw[key][k, 3] for key in ["damage", "present", "motion"]], 3),
            )
    for pool in ("all", "quiet32"):
        for key in ("present", "motion"):
            pred = raw[key][:, 3]
            for cut in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
                ids = np.flatnonzero((pred >= cut) & sets[pool])
                if len(ids) < 10:
                    continue
                ids = ids[np.lexsort((-pred[ids], z["t"][r[ids]], z["r"][r[ids]]))]
                ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
                correct = ids[death[ids]]
                ci = c.intervals(frame.iloc[ids], np.ones(len(ids)), y[ids, 3:4])
                out.append(
                    dict(
                        split="alert",
                        scope=pool,
                        task="rival",
                        model=key,
                        cut=cut,
                        n=len(ids),
                        positive=len(correct),
                        miss=len(ids) - len(correct),
                        observed=len(correct) / len(ids),
                        lead=np.median(dt[correct]) / 64 if len(correct) else None,
                        forecast=pred[ids].mean(),
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                    )
                )


def compare(out, frame, y, sets, raw, split):
    pairs = dict(
        motion=["present", "earlier", "wrong", "damage", "threat"],
        present=["both", "damage", "threat"],
        both=["aim", "damage", "threat"],
        threat=["history"],
    )
    loss = {key: (v - y) ** 2 for key, v in raw.items()}
    scopes = (
        "all",
        "first",
        "untouched",
        "quiet32",
        "quiet_first",
        "recent",
        "quiet_on",
        "quiet_new",
        "ongoing",
        "multiple_helpers",
        "exclude_tick",
    )
    for name in scopes:
        keep = np.flatnonzero(sets[name])
        args = []
        gains = []
        choices = pairs.copy()
        if name in ("quiet32", "quiet_first", "untouched", "quiet_on"):
            choices.update(refit_motion=["refit_present", "motion"], refit_present=["refit_damage", "present"])
        for model, refs in choices.items():
            for ref in refs:
                for i, label in ((3, "rival"), (2, "open"), (1, "turn"), (6, "joint")):
                    if name not in ("all", "first", "quiet32", "recent") and label not in ("rival", "open"):
                        continue
                    if i == 6:
                        score = loss[model][keep].sum(1)
                        base = loss[ref][keep].sum(1)
                    else:
                        score = loss[model][keep, i]
                        base = loss[ref][keep, i]
                    gains.append(base - score)
                    args.append(
                        dict(
                            split=split,
                            scope=name,
                            task=label,
                            model=model,
                            ref=ref,
                            n=len(keep),
                            score=score.mean(),
                            base=base.mean(),
                            gain=gains[-1].mean(),
                        )
                    )
        ci = c.intervals(frame.iloc[keep], np.ones(len(keep)), np.column_stack(gains))
        for i, line in enumerate(args):
            out.append(dict(**line, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def evaluate(pack, dest):
    started = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, sets, clocks = m.inputs(frame, z, bank, memory, events)
    dt, cause = p.compete(z, events, r, b, times)
    y = np.eye(6)[cause]
    data, support = align(frame, z, bank, events, r, b, features, sets)
    x, keys = bu.shared(data, np.empty((len(r), 0)))
    _, idx, group = np.unique(frame.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    print("shapes", x.shape, "quiet", int(sets["quiet32"].sum()), round(time.monotonic() - started, 1))
    full = p.summarise(x, y[:, 1:], group[r], sets["all"])
    quiet = p.summarise(x, y[:, 1:], group[r], sets["quiet32"])
    small = {k: keys[k] for k in ("damage", "present", "motion")}
    out = []
    sub = frame.iloc[r].reset_index(drop=True)
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        assert np.array_equal(cv[0][:, idx][:, group], cv[0])
        raw = p.forecast(x, y[:, 1:], full, cv, r, idx, keys)
        raw.update({"refit_" + k: v for k, v in p.forecast(x, y[:, 1:], quiet, cv, r, idx, small).items()})
        raw = {k: p.cumulative([v]) for k, v in raw.items()}
        print(
            split,
            round(time.monotonic() - started, 1),
            {k: round(float(((v[:, 3] - y[:, 3]) ** 2).mean()), 7) for k, v in raw.items() if k in keys},
        )
        if split == "strict":
            observations(out, sub, z, r, b, y, dt, sets, support, raw)
        compare(out, sub, y, sets, raw, split)
    table = pd.DataFrame(out)
    assert not table.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    table.to_csv(dest, index=False, float_format="%.9f")
    print("rows", len(table), round(time.monotonic() - started, 1))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = q.trades()
    study(*pack, *a.scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()
