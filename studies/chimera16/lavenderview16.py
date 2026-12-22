"""Lavender. CT first-person review during observed defuse touches.

Predeclared primary: at each living 0->1 flag with a living T, forecast
a live interruption within 64 ticks. Compare own+public with added CT
support and anonymous acoustic reports. Do not infer intent. Neither
death, completion nor round end while holding is a live interruption.
Forecast each touch including repeats. Hold out event, teams and map
for the main estimates. Series intervals resample frozen predictions.

At +16 ticks, restrict to the continuous holds still in progress, then
refit the frozen predictors in that same risk set. An opponent may
have died in the meantime. Stick means recorded completion by the same
holder in this continuous spell. Win is the CT outcome by round end.
No hidden enemy data outside public survivor counts and anonymous
potential in-range signals. Shared friendly telemetry is assumed.
Kits come from the latest available plant or postplant snapshot,
possibly stale. The buffer uses a nominal 40s clock minus elapsed
time when the flag began and 5s or 10s required. Timer pressure,
attempt count, kit and survivor counts are in all models.

Ridge uses fixed penalty 25. The complete and win labels are separate.
Retap means the same player eventually starts again. Fight requires
that player's gun discharge in the 64 ticks starting at a live
interruption. Allyfire is a discharge during a variable-length hold,
with no claim of intent. First-call coverage counts one earliest
qualifying alert per round including all false alarms. First-call
median lead is restricted to correct predictions. Observed rows
describe onset subgroups even at +16 unless labeled new or explicitly
partitioned by new gun reports. All secondary contrasts are exploratory.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast
from foxgloveview16 import matrix
from fuseclock16 import rounds
from history16 import OUT, development
from rotateroute16 import bootstrap


def touches(d):
    with np.load(OUT / "fusekit-local.npz") as z:
        kits = {r: [(0, kit)] for r, kit in zip(z["r"], z["kit"][:, -1], strict=True)}
    with np.load(OUT / "fusepulse-local.npz") as z:
        for r, age, x in zip(z["r"], z["age"], z["x"], strict=True):
            kits[r].append((int(age * 64), x[-1, :, 15] > 0))
    for r, _plant, _bomb, x, e in rounds(d):
        holes = np.flatnonzero((x == 0).all((1, 2)))
        for k in holes:
            assert k > 0
            x[k] = x[k - 1]
        alive = x[:, :, 0] > 0
        active = alive & (x[:, :, 1] > 0)
        assert not active[0].any() and not active[:, :5].any()
        starts, who = np.where(active[1:] & ~active[:-1])
        starts = starts + 1
        for q, (t, i) in enumerate(zip(starts, who, strict=True)):
            end = t
            while end < len(x) and active[end, i]:
                end += 1
            duration = end - t
            success = e[t : end + 1, i, 2].any()
            death = end < len(x) and not alive[end, i]
            live = end < len(x) and alive[end, i] and not success
            row = dict(
                r=r,
                t=t,
                i=i,
                initial=q == 0,
                attempt=q,
                previous=(i in who[:q]),
                contested=alive[t, :5].any(),
                support=alive[t, 5:].sum() > 1,
                win=d.win.iloc[r] == 0,
                quick=live and duration <= 64,
                brief=live and duration <= 32,
                death=death,
                complete=success,
                release=live,
                duration=duration,
                hold=duration >= 128,
                valid16=duration > 16 and t + 16 < len(x) - 1,
                ongoing=t < len(x) - 1,
                holes=len(holes),
                mismatch=success and d.win.iloc[r] != 0,
            )
            assert sum((success, death, live)) == 1
            if live:
                assert end < len(x) - 1
            assert not row["mismatch"] and row["ongoing"]
            row.update(
                fight=bool(live and e[end : end + 64, i, 4].any()),
                retap=bool(active[end + 1 :, i].any()),
                allyfire=bool(np.delete(e[t:end, 5:, 4].any(0), i - 5).any()),
            )
            yield row, kits[r], x, e


def report(x, e, cut, j):
    """No source IDs or hidden enemy coordinates in the returned estimates.
    Count 125ms bins with one or more in-range events and no same-type
    friendly event (including the listener) in range in that bin."""
    lo = max(0, cut - 15)
    r, i, ch = np.where(e[lo : cut + 1][:, :, [6, 4]])
    tt = r + lo
    dist = np.linalg.norm(x[tt, i, 2:5] - x[tt, j, 2:5], axis=-1)
    use = dist <= np.where(ch == 0, 1100, 2000)
    bins = np.zeros((2, 2, 2), bool)
    bins[i[use] // 5, ch[use], (cut - tt[use]) // 8] = True
    visible = bins[0] & ~bins[1]
    # Additional coarse acoustic sensitivity, not a claim of localization.
    active = use & visible[ch, (cut - tt) // 8]
    offset = x[tt, i, 2:4] - x[tt, j, 2:4]
    angle = np.arctan2(offset[:, 1], offset[:, 0]) - np.deg2rad(x[tt, j, 5])
    facing = np.cos(angle) > 0.5
    near = dist <= np.where(ch == 0, 550, 1000)
    return visible.sum(1), [np.any(active & facing), np.any(active & ~facing), np.any(active & near)]


def state(row, kits, x, e, cut):
    i = row["i"]
    prev = max(0, cut - 16)
    now = x[cut]
    then = x[prev]
    allies = np.flatnonzero((now[:, 0] > 0) & (np.arange(10) >= 5) & (np.arange(10) != i))
    count = len(allies)
    rival = (now[:5, 0] > 0).sum()
    _last, kit = max((v for v in kits if v[0] <= cut), key=lambda v: v[0])
    spare = 40 - row["t"] / 64 - (5 if kit[i] else 10)
    base = [
        1,
        cut / 1280,
        spare <= 2,
        spare < 0,
        count == 0,
        count,
        rival,
        rival == 0,
        now[i, 0] / 100,
        kit[i],
        kit[allies].any(),
        row["previous"],
        not row["initial"],
    ]
    xyz = now[:, 2:5]
    speed = np.linalg.norm(xyz - then[:, 2:5], axis=-1) / 60
    turn = 1 - np.cos(np.deg2rad(now[:, 5] - then[:, 5]))
    log = e[prev + 1 : cut + 1]
    hurt = then[:, 0] > now[:, 0]
    shots = log[:, :, 4].any(0)
    steps = log[:, :, 6].any(0)
    owner = [
        speed[i],
        speed[i] < 0.1,
        turn[i],
        now[i, 6] / 60,
        abs(now[i, 6] - then[i, 6]) / 60,
        now[i, 7],
        hurt[i],
        steps[i],
        shots[i],
    ]
    common = [shots[allies].any(), steps[allies].any(), hurt[allies].any(), now[allies, 0].sum() / 100]
    sound, probe = report(x, e, cut, i)

    def details(j):
        offset = xyz[j] - xyz[i]
        delta = np.arctan2(offset[1], offset[0]) - np.deg2rad(now[j, 5])
        old = np.linalg.norm(then[j, 2:5] - then[i, 2:5])
        gap = np.linalg.norm(offset)
        return [np.exp(-gap / 500), (old - gap) / 60, np.cos(delta), speed[j], turn[j], shots[j], hurt[j]]

    if count:
        order = allies[np.argsort(np.linalg.norm(xyz[allies] - xyz[i], axis=1))]
        near = details(order[0])
        wrong = details(order[-1])
        swap, false = report(x, e, cut, order[0])
    else:
        near = wrong = [0] * 7
        swap = sound
        false = probe
    return dict(
        base=base, owner=owner, common=common, sound=sound, near=near, wrong=wrong, swap=swap, probe=probe, false=false
    )


def panel(d):
    rows = []
    blocks = []
    # Stream audit only. Never input a demo-wide availability indicator.
    available = {}
    for (series, demo), group in d.groupby(["series", "demo"]):
        with np.load(OUT / "fusepush_local" / f"{series}_{demo}.npz") as bank:
            for r in group.index:
                available[r] = bool(bank["steps"])
    for row, kits, x, e in touches(d):
        if not row["contested"]:
            continue
        t = row["t"]
        assert t >= 32
        v = state(row, kits, x, e, t)
        prev = state(row, kits, x, e, t - 16)
        # Earlier control contributes no timer, repeat or prior history variable.
        row.update(
            kit=v["base"][9],
            step=v["sound"][0] > 0,
            gun=v["sound"][1] > 0,
            nearby=v["near"][0] > np.exp(-1),
            allyshot=v["common"][0],
            many=v["base"][5] > 1,
            still=v["owner"][1],
        )
        i = row["i"]
        v["one"] = state(row, kits, x, e, t - 1)["owner"]
        pose = x[t - 16 : t + 1 : 4, i]
        motion = np.diff(pose[:, 2:5], axis=0)
        v["tempo"] = np.r_[
            np.linalg.norm(motion, axis=1) / 15,
            np.linalg.norm(np.diff(motion, axis=0), axis=1) / 15,
            pose[:-1, 7],
            np.diff(pose[:, 6]) / 45,
        ]
        row.update(
            stream=available[row["r"]],
            quiet_duck=v["owner"][5] > 0.5 and not v["owner"][7],
            quiet_before=v["one"][5] > 0.5 and not v["one"][7],
            ownstep=v["owner"][7],
            duck=v["owner"][5] > 0.5,
            ownfast=v["owner"][0] > 0.5,
            sounddiff=np.any(v["sound"] != v["swap"]),
            orientation=v["probe"] != v["false"],
        )

        v["eight"] = state(row, kits, x, e, t - 8)["owner"]
        blocks.append(v | {"old_" + k: z for k, z in prev.items() if k != "base"})
        if row["valid16"]:
            new = state(row, kits, x, e, t + 16)
            row.update(
                ally16=new["base"][5] > 0,
                newstep=new["sound"][0] > 0,
                newgun=new["sound"][1] > 0,
                newsounddiff=np.any(new["sound"] != new["swap"]),
                neworientation=new["probe"] != new["false"],
                newallyshot=new["common"][0],
            )
            # Only changes to public and health factors at +16.
            new["base"] = (np.array(new["base"], float) - v["base"])[[4, 5, 6, 7, 8, 9, 10]]
            blocks[-1].update({"new_" + k: z for k, z in new.items()})
        rows.append(row)
    return pd.DataFrame(rows), blocks


def design(data, age):
    owner = "base owner"
    role = owner + " common near"
    full = role + " sound"
    specs = dict(
        public="base",
        owner=owner,
        role=role,
        pulses=owner + " sound",
        full=full,
        swap=role + " swap",
        far=owner + " common wrong sound",
        prior_audio=role + " old_sound",
        prior_role=owner + " old_common old_near sound",
    )
    if age:
        # Refresh only at +16 when the original defuse continues. The
        # reference contains the identical onset history, plus a public
        # roster/kit/health change control at +16 for later comparisons.
        core = full + " new_base"
        move = core + " new_owner"
        combo = move + " new_common new_near"
        specs = dict(
            frozen=full,
            current=core,
            motion=move,
            role=combo,
            full=combo + " new_sound",
            swap=combo + " new_swap",
            far=move + " new_common new_wrong new_sound",
            prior=core + " old_owner old_common old_near old_sound",
            prior_audio=combo + " old_sound",
            prior_role=move + " old_common old_near new_sound",
        )
        # Repeating the exact onset blocks mimics ridge reweighting
        # alone, without any action from the new interval.
        specs["duplicate"] = core + " owner common near sound"
        specs.update(
            directional=specs["full"] + " new_probe",
            wrong_direction=specs["full"] + " new_false",
            old_direction=specs["full"] + " old_probe",
        )
    else:
        specs.update(
            last_tick="base one common near sound",
            minus_eight="base eight common near sound",
            directional=full + " probe",
            wrong_direction=full + " false",
            old_direction=full + " old_probe",
            lag_holder="base old_owner common near sound",
            no_holder="base common near sound",
        )
    keys = sorted(set(" ".join(specs.values()).split()))
    if not age:
        keys.append("tempo")
    blocks = {k: np.asarray([row[k] for row in data], float) for k in keys}
    if not age:
        blocks.update(posture=blocks["owner"][:, [5]], rest=np.delete(blocks["owner"], 5, axis=1))
        blocks["angles"] = blocks["owner"][:, 2:5]
        blocks["movement"] = blocks["owner"][:, :2]
        blocks["acts"] = blocks["owner"][:, 6:]
        specs["no_angles"] = "base posture movement acts common near sound"
        specs["no_movement"] = "base posture angles acts common near sound"
        specs["no_actions"] = "base posture movement angles common near sound"
        specs["posture"] = "base posture"
        specs["no_posture"] = "base rest common near sound"
        blocks["nostep"] = np.delete(blocks["owner"], 7, axis=1)
        blocks["lag_step"] = blocks["old_owner"][:, 7:8]
        specs.update(
            smooth=full + " tempo",
            smooth_no_step="base nostep common near sound tempo",
            smooth_lag_step="base nostep lag_step common near sound tempo",
        )
    if age:
        for suffix in ["owner", "common", "near", "sound"]:
            blocks["change_" + suffix] = blocks["new_" + suffix] - blocks[suffix]
        specs["delta"] = core + " change_owner change_common change_near change_sound"
    return matrix(blocks, specs)


def evaluate(d, frame, age, split, y, p, rows):
    r = frame.r.to_numpy()
    tick = frame.t.to_numpy()
    lead = (frame.duration.to_numpy() - age) / 64
    assert (lead > 0).all()
    allrows = np.ones(len(r), bool)
    ref = "owner" if not age else "frozen"
    scopes = dict(
        all=allrows,
        initial=frame.initial.to_numpy(),
        ally=frame.support.to_numpy(),
        alone=~frame.support.to_numpy(),
        many=frame.many.to_numpy(),
    )
    for scope, sel in scopes.items():
        if not sel.any() or (split != "strict" and scope != "all"):
            continue
        stats = bootstrap(d, r[sel])
        spec = dict(split=split, age=age, test="score", scope=scope, n=sel.sum(), rounds=len(np.unique(r[sel])))
        for key, z in y.items():
            if (scope != "all" or split != "strict") and key not in ("quick", "win"):
                continue

            for k in p:
                if k == "full":
                    continue
                if split != "strict" and k not in (ref, "lag_holder", "last_tick", "smooth_no_step", "smooth_lag_step"):
                    continue
                if scope != "all" and k not in (
                    ref,
                    "far",
                    "swap",
                    "role",
                    "lag_holder",
                    "last_tick",
                    "smooth_no_step",
                    "smooth_lag_step",
                ):
                    continue
                if key not in ("quick", "complete", "win") and k != ref:
                    continue
                model, compare = (
                    ("directional", "full")
                    if k == "directional"
                    else ("directional", k)
                    if k in ("wrong_direction", "old_direction")
                    else ("full", k)
                )
                if k.startswith("smooth"):
                    model, compare = "smooth", "full" if k == "smooth" else k
                base = p[model][key][sel]
                loss = (base - z[sel]) ** 2
                alt = (p[compare][key][sel] - z[sel]) ** 2
                rows.append(
                    dict(
                        **spec,
                        label=key,
                        model=model,
                        ref=compare,
                        hits=z[sel].sum(),
                        rate=z[sel].mean(),
                        forecast=base.mean(),
                        brier=loss.mean(),
                        baseline=alt.mean(),
                        **stats(alt - loss),
                    )
                )
    if split != "strict":
        return
    for name in ["full", ref]:
        for label in ["quick", "complete", "win"]:
            q = p[name][label]
            for threshold in (0.4, 0.5, 0.6, 0.7):
                ix = first(r, tick, q, q >= threshold)
                if not len(ix):
                    continue
                h = ix[y[label][ix]]
                stats = bootstrap(d, r[ix])(y[label][ix].astype(float))
                # Completion and quick release end at the first flag
                # break. A round outcome can occur later, so no exact
                # lead is reported for win here.
                rows.append(
                    dict(
                        split=split,
                        age=age,
                        test="first_call",
                        label=label,
                        model=name,
                        threshold=threshold,
                        n=len(ix),
                        rounds=len(np.unique(r)),
                        hits=len(h),
                        false=len(ix) - len(h),
                        forecast=q[ix].mean(),
                        rate=len(h) / len(ix),
                        low=stats["low"],
                        high=stats["high"],
                        series=stats["series"],
                        median_s=np.median(lead[h]) if len(h) and label != "win" else None,
                        lead_quarter=(lead[h] >= 0.25).sum() if label != "win" else None,
                        lead_one=(lead[h] >= 1).sum() if label != "win" else None,
                        won=y["win"][ix].sum(),
                    )
                )
                if name == "full" and threshold == 0.6 and label != "win":
                    for j in ix[:2]:
                        print(
                            "case",
                            age,
                            label,
                            r[j],
                            d.iloc[r[j]]["map"],
                            "tick",
                            tick[j],
                            "slot",
                            frame.i.iloc[j],
                            "ally",
                            frame.support.iloc[j],
                            "kit",
                            frame.kit.iloc[j],
                            "prob",
                            round(q[j], 3),
                            "actual",
                            y[label][j],
                            "remaining",
                            lead[j],
                            "CTwin",
                            y["win"][j],
                        )


def main():
    d = development()[0]
    v, data = panel(d)
    rows = []
    print("contested, initial, rounds", len(v), v.initial.sum(), v.r.nunique())
    print(
        "known kit mismatch at successful completion",
        ((v.duration == 320) != v.kit)[v.complete].sum(),
        v.complete.sum(),
    )
    for age in (0, 16):
        use = np.flatnonzero(v.valid16) if age else np.arange(len(v))
        sub = v.iloc[use]
        row_only = sub.newsounddiff.sum() if age else sub.sounddiff.sum()
        sector = sub.neworientation.sum() if age else sub.orientation.sum()
        rows.append(
            dict(
                age=age,
                test="acoustic_audit",
                n=len(sub),
                rounds=sub.r.nunique(),
                different_bins=int(row_only),
                different_sector=int(sector),
                missing_stream=int((~sub.stream).sum()),
                kit_mismatch=((sub.duration == 320) != sub.kit)[sub.complete].sum(),
                complete=sub.complete.sum(),
            )
        )
        x, forms = design([data[j] for j in use], age)
        y = {k: sub[k].to_numpy(bool) for k in ["quick", "complete", "death", "release", "retap", "fight", "win"]}
        for split, p in forecast(d, dict(r=sub.r.to_numpy()), x, forms, y):
            evaluate(d, sub, age, split, y, p, rows)
        groups = dict(
            all=sub.t > 0,
            ally=sub.support,
            alone=~sub.support,
            initial=sub.initial,
            nearby=sub.nearby,
            gun=sub.gun,
            step=sub.step,
            allyshot=sub.allyshot,
            still=sub.still,
            crouched=sub.duck,
            upright=~sub.duck,
            fast=sub.ownfast,
            many=sub.many,
        )
        if age:
            gun = sub.newgun.astype(bool)
            other = sub.newallyshot.astype(bool)
            ally = sub.ally16.astype(bool)
            groups.update(
                newgun=gun,
                newstep=sub.newstep,
                newallyshot=other,
                anonymous_only=gun & ~other & ally,
                ally_only=other & ~gun & ally,
                neither=~other & ~gun & ally,
                both=gun & other & ally,
                solo_report=gun & ~ally,
            )
        else:
            for field in ["quiet_duck", "quiet_before"]:
                groups[field] = sub.initial & sub[field]
                groups[field + "_sound_demos"] = sub.initial & sub[field] & sub.stream
                groups[field + "_other"] = sub.initial & ~sub[field]
            groups.update(
                first_crouch=sub.initial & sub.duck,
                first_upright=sub.initial & ~sub.duck,
                first_crouch_step=sub.initial & sub.duck & sub.ownstep,
                first_stand_step=sub.initial & ~sub.duck & sub.ownstep,
                first_stand_quiet=sub.initial & ~sub.duck & ~sub.ownstep,
                ally_crouch=sub.support & sub.duck,
                solo_crouch=~sub.support & sub.duck,
            )

        for group, flag in groups.items():
            for fast in [None, True, False] if group in ("all", "ally", "alone", "initial") else [None]:
                part = sub[flag if fast is None else flag & (sub.quick == fast)]
                if not len(part):
                    continue
                rows.append(
                    dict(
                        age=age,
                        test="observed",
                        scope=group,
                        label="all" if fast is None else "quick" if fast else "other",
                        n=len(part),
                        rounds=part.r.nunique(),
                        hits=part.quick.sum(),
                        rate=part.quick.mean(),
                        median_s=(part.duration.median() - age) / 64,
                        won=part.win.sum(),
                        retap=part.retap.sum(),
                        fight=part.fight.sum(),
                        complete=part.complete.sum(),
                        death=part.death.sum(),
                        release=part.release.sum(),
                        allyfire=part.allyfire.sum(),
                    )
                )
    df = pd.DataFrame(rows)
    columns = ["test", "age", "split", "scope", "label", "model", "ref", "n", "rounds", "hits", "rate"]
    df[columns + [k for k in df.columns if k not in columns]].to_csv(
        OUT / "lavenderview.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
