"""Dolomite. Updating a friendly cover prediction when an ally takes fire.

Spectator development study. Start at the same 2,882 first friendly
wounds as Citrine, after a no-screen pause 32 ticks after a gun kill.
A single shooter dealt opposing firearm HP to one teammate within
1.5 seconds of that pause. Keep lethal hits. Name the first different
ally to return gun damage to the same shooter within two seconds after
injury, provided that shooter killed the injured friend and this helper
subsequently killed the shooter and survived through the end of that
window or earlier round end. Earlier outgoing damage does not censor a
return. Ties, absent replies and failed conversions are null. The shooter
is used for bookkeeping of outcomes only. The method does not identify
or locate the shooter in forecasts, or establish deliberate assistance.

Fixed primary. Strict summed Brier for the five possible trading helpers
plus null at injury time. Update versus Old, both refit on identical rows.
Each knows the victim identity, elapsed time, friendly HP losses and
deaths by forecast, and which helpers are still alive. Old uses frozen
friendly poses, discharges and reports from the original pause. Update
refreshes them. No identity, actual pose, hit credit or HP from opposing
players enters the features. Previous possible screen flags are omitted.
Friendly inputs include gear, heading, activity and shared wall geometry
at hypothetical points in front of the victim, as in Citrine. Use the last
observed living pose at or before the decision on the 8-tick grid. No
future pose interpolation. No new pose is needed if that player is
dead. Reports stop at that friendly death.

Anonymous sound proxies: last 32 ticks including decision, four 8-tick
bins, as in Beryl. Gun and step messages within nominal 2000/1100 units.
Suppress self and mask when another friendly emits in range in the same
channel and bin. Only the binary yaw quadrants are retained for each
listener. When generating reports, interpolate between demo poses known
by cutoff, holding the final sample forward up to seven ticks. Exact
hearing, sharing and attention unknown. The proxy is optional. No unseen
opponent data are used outside constructing proxies and labels.

Secondary targets are first helper, helper surviving, trade, and fresh
trade with survival. Fresh requires the first helping gunshot at least
32 ticks after forecast and none in the preceding 32 ticks. Unmatched
shots do not count as fresh. Also update 16 ticks after injury for injuries
during the first 80 ticks after pause, where the archive covers +16 and
the round is still active. A response by the new cutoff counts as null
regardless of later events, with no retrospective exclusion of early
replies. Compare to fits from the same rows and elapsed time.

Silent omits all reports, Motion also freezes friendly discharges
and steps at the first pause. Timing adds the report timing to Silent.
Listener substitutes another team member's reports, Early repeats
only older bins. Delay and Rotate shift the helper's paired gun/step
sectors by two bins or one quadrant. Wrong swaps helper features with
a peer, preserving the team summaries. Close/uniform keep the update
probabilities but distribute them by proximity or uniformly. Onset
refits on +16 targets with poses and reports frozen at injury.

Ridge models the six rates in parallel with a shared within-lineup
allocation trained conditional on the first reply. Nested outcomes
are capped by the respective broader events. No reply is assigned if
no candidate survives to decision. Each helper target competes with
all its other possible helpers and the null.

Additional no-report audit compares Silent to its earlier-input fits
without reports at either clock. Rate_only updates occurrence while
keeping the earlier allocation. Choice_only updates helper allocation
alone. Rate probabilities below 1e-7 are floored to break ties by
helper shares when comparing rankings. Neither comparison uses an
opponent's status. All variants use the same eligibility screens.

Panel intervals hold predictions fixed, resampling development series.
Strict excludes map, teams and event. Other folds overlap. Positive gains
favor the named model. One alert per round and side starting at the first
eligible threshold crossing. Budgets use retrospective thresholds. Lead
is median seconds from current decision among hits. Console offsets are
ticks from injury and team slots are one-based. Overlapping pauses can
describe the same wound. Unique keeps its latest qualifying pause.
"""

import numpy as np
import pandas as pd
from citrinecue16 import initialize, pairspace
from history16 import OUT
from peonycue16 import slot
from teakcue16 import stats
from varisciteview16 import ridge


def harvest():
    z = initialize()
    use = np.where(z["victim"] >= 0)[0]
    r, t = z["r"][use], z["tick"][use]
    parts = []
    for part in range(4):
        with np.load(OUT / f"dahliagrid-{part}-local.npz") as f, np.load(OUT / f"camelliacue-{part}-local.npz") as c:
            np.testing.assert_array_equal(f["ix"], c["ix"])
            parts.append((f["kills"][:, :2], f["x"][:, 3:], c["remaining"]))
    index = pd.MultiIndex.from_arrays(np.concatenate([p[0] for p in parts]).T)
    good = ~index.duplicated(keep=False)
    loc = index[good].get_indexer(pd.MultiIndex.from_arrays([r, t - 32]))
    assert loc.min() >= 0
    poses = np.concatenate([p[1] for p in parts])[good][loc]
    left = np.concatenate([p[2] for p in parts])[good][loc] - 32
    raw = np.load(OUT / "popfire-local.npz")["events"]
    return z, use, poses, left, raw


def cohort(data, delay):
    z, ix, poses, left, raw = data
    allowed = (z["injury"][ix] + delay <= 96) & (z["injury"][ix] + delay <= left)
    if delay == 0:
        assert allowed.all()
    ix = ix[allowed]
    count = z["size"][ix]
    g = np.repeat(np.arange(len(ix)), count)
    start = count.cumsum() - count
    pos = np.arange(len(g)) - start[g]
    j = z["team_start"][ix[g]] + pos
    slot_id = z["slot"][j]
    victim = z["victim"][ix]
    vic = np.where(slot_id == victim[g])[0]
    assert len(vic) == len(ix) and (g[vic] == np.arange(len(ix))).all()
    h = np.where(slot_id != victim[g])[0]
    args = (
        "tick",
        "r",
        "source",
        "victim",
        "helper",
        "injury",
        "reply",
        "shot_at",
        "alive",
        "traded",
        "h_dead",
        "s_dead",
        "v_dead",
        "side",
        "group",
    )
    t = {key: z[key][ix] for key in args}
    t.update(
        g=g,
        slot=slot_id,
        peer=start[g] + (pos + 1) % count[g],
        v=vic[g[h]],
        h=h,
        ix=ix,
        poses=poses[allowed],
        frame=z["frame"].iloc[ix].reset_index(drop=True),
        folds=z["folds"],
        delay=delay,
        vic=vic,
        rows=g[h],
        sizes=count - 1,
    )
    t["start"] = t["sizes"].cumsum() - t["sizes"]
    t["other"] = t["start"][g[h]] + (np.arange(len(h)) - t["start"][g[h]] + 1) % t["sizes"][g[h]]
    np.testing.assert_array_equal(t["poses"][g, :5, slot_id], z["past"][j])
    t["when"] = t["tick"] + t["injury"] + delay
    t["raw"] = raw
    return t


def sensor(t, clock):
    """Synthetic anonymous report renderer, no source returned."""
    raw = t["raw"]
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    n = len(lo)
    notes = np.zeros((n, 10, 2, 4, 4), bool)
    own = np.zeros((n, 10, 2, 4))
    deaths = np.zeros((n, 10), bool)
    loss = np.zeros((n, 10))
    past = np.zeros((n, 10, 5, 15), dtype="f")
    for k, (l, r) in enumerate(zip(lo, hi, strict=True)):
        _, tick, a, b, gun, kind, dmg = raw[l:r].T
        observed = (tick > t["tick"][k]) & (tick <= t["when"][k]) & (b >= 0) & (b // 5 == t["side"][k])
        hurt = observed & (kind == 0)
        np.add.at(loss[k], b[hurt], dmg[hurt])
        dead = observed & (kind == 1)
        deaths[k, b[dead]] = True
        last = 4 + (clock[k] - t["tick"][k]) // 8
        # Fill from past only, including the last alive sample of a fallen
        # friend. Nothing after the grid decision is available here.
        bank = t["poses"][k, : last + 1].copy()
        for m in range(1, last + 1):
            gaps = bank[m, :, 5] <= 0
            bank[m, gaps] = bank[m - 1, gaps]
        past[k] = bank[-5:].transpose(1, 0, 2)
        lag = clock[k] - tick
        shot = (kind == 2) & (gun == 1)
        take = (a >= 0) & (lag >= 0) & (lag < 32) & (shot | (kind == 3))
        if not take.any():
            continue
        src = a[take]
        channel = shot[take].astype(int)
        age = lag[take] // 8
        np.add.at(own[k], (src, channel, age), 1)
        tg = tick[take] - t["tick"][k] + 32
        u = tg // 8
        frac = (tg % 8)[:, None, None] / 8
        xyz = bank[u, :, :3] * (1 - frac) + bank[np.minimum(u + 1, last), :, :3] * frac
        delta = xyz[np.arange(len(src)), src, None] - xyz
        ears = np.arange(10)
        team = ears // 5 == t["side"][k]
        near = (np.linalg.norm(delta, axis=2) <= np.where(channel, 2000, 1100)[:, None]) & (src[:, None] != ears) & team
        gone = np.full(10, np.iinfo(np.int64).max)
        np.minimum.at(gone, b[dead], tick[dead])
        near &= tick[take, None] <= gone
        friend = src[:, None] // 5 == ears // 5
        group = (4 * channel[:, None] + age[:, None]) * 10 + ears
        clean = np.bincount(group[near & friend], minlength=80) == 0
        m, q = np.where(near & ~friend & clean[group])
        theta = np.rad2deg(np.arctan2(delta[m, q, 1], delta[m, q, 0])) - bank[-1, q, 3]
        sector = ((theta + 45) % 360 // 90).astype(int)
        notes[k, q, channel[m], age[m], sector] = True
    people = t["g"], t["slot"]
    return dict(past=past[people], cue=notes[people], own=own[people], dead=deaths[people], damage=loss[people])


def prepare(t, base):
    if base is None:
        t["old"] = sensor(t, t["tick"])
    else:
        keep = np.isin(base["ix"], t["ix"])
        a, b = keep[base["g"]], keep[base["rows"]]
        np.testing.assert_array_equal(base["slot"][a], t["slot"])
        for key, src in (("old", "old"), ("onset", "now")):
            t[key] = {name: q[b if name in ("spacing", "sight", "aligned") else a] for name, q in base[src].items()}
    now = sensor(t, t["when"])
    t["now"] = now
    for state in ("old", "now") if base is None else ("now",):
        obj = t | t[state]
        pairspace(obj)
        t[state].update({k: obj[k] for k in ("spacing", "sight", "aligned")})
    r = t["rows"]
    viable = ~now["dead"][t["h"]]
    t["available"] = viable
    count = np.add.reduceat(viable.astype(int), t["start"])
    t["count"] = count
    answered = (t["helper"] >= 0) & (t["tick"] + t["reply"] > t["when"])
    shot = t["shot_at"] + t["tick"] - t["when"]
    prior = now["own"][:, 1].sum(1) > 0
    chosen = (t["slot"][t["h"]] == t["helper"][r]) & answered[r]
    assert viable[chosen].all() and np.array_equal(
        np.add.reduceat(chosen.astype(int), t["start"]), answered.astype(int)
    )
    quiet = np.zeros(len(answered), bool)
    quiet[r[chosen]] = ~prior[t["h"][chosen]]
    both = t["traded"] & t["alive"]
    fresh = quiet & (shot >= 32) & (t["shot_at"] < 999)
    t.update(
        chosen=chosen,
        targets=dict(
            reply=answered,
            alive=answered & t["alive"],
            trade=answered & t["traded"],
            both=answered & both,
            fresh=answered & fresh,
            clean=answered & fresh & both,
        ),
        late=fresh,
    )
    t["lead"] = np.where(answered, t["reply"] - t["injury"] - t["delay"], 999)
    # Repeated clocks for an injury keep the last available no-screen pause.
    key = 2 * t["r"] + t["side"]
    order = np.lexsort((-t["tick"], t["when"], key))
    first = np.r_[True, (np.diff(key[order]) != 0) | (np.diff(t["when"][order]) != 0)]
    unique = np.zeros(len(key), bool)
    unique[order[first]] = True
    t["unique"] = unique
    u, group = np.unique(t["group"], return_inverse=True)
    t["group"] = group
    t["folds"] = {k: [(a[u], b[u]) for a, b in folds if b[u].any()] for k, folds in t["folds"].items()}
    print(
        "risk", t["delay"], len(r), len(count), unique.sum(), {k: v.sum() for k, v in t["targets"].items()}, flush=True
    )


def features(t, name):
    state = t["old" if name.startswith("old") else ("onset" if name.startswith("onset") else "now")]
    if name.endswith("silent"):
        name = "silent"
    x = state["past"][:, -1]
    a = state["past"][:, -3]
    drift = (x[:, :3] - a[:, :3]) / 60
    dyaw = np.deg2rad(x[:, 3] - a[:, 3])
    own = state["own"]
    c = state["cue"]
    if name == "motion":
        own = t["old"]["own"]
    body = np.c_[
        x[:, 5] / 100,
        x[:, 6] / 100,
        x[:, 7] / 4000,
        x[:, 8] > 0,
        x[:, 9:15],
        np.linalg.norm(drift, axis=1),
        np.abs(np.sin(dyaw)),
        1 - np.cos(dyaw),
        own[:, :, :2].sum(2),
        own[:, :, 2:].sum(2),
        own.any(2),
    ]
    k = {"early": 3, "listener": 2, "delay": 4, "rotate": 1}.get(name, 0)
    if name == "listener":
        c = c[t["peer"]]
    if name == "early":
        c = np.repeat(c[:, :, 2:], 2, axis=2)
    direction = name not in ("silent", "motion", "timing")
    if name not in ("silent", "motion"):
        body = np.c_[body, c.any(3).reshape(len(x), 8)]
    if direction:
        body = np.c_[body, c.any(2).reshape(len(x), 8)]
    h = t["h"]
    v = t["vic"]
    raw = np.c_[body[h], state["spacing"], state["sight"]]
    if direction:
        raw = np.c_[raw, state["aligned"][:, k]]
    if name == "wrong":
        raw = raw[t["other"]]
    now = t["now"]
    team = np.c_[
        np.ones(len(v)),
        t["side"],
        t["injury"] / 96,
        t["count"] / 4,
        now["damage"][v].clip(max=100) / 100,
        now["dead"][v],
        body[v],
        np.maximum.reduceat(raw, t["start"], axis=0),
    ]
    assert np.isfinite(team).all()
    return raw, team


def forecast(t):
    y = np.column_stack(list(t["targets"].values())).astype(float)
    rows = t["rows"]
    m = t["available"]
    start = t["start"]
    count = t["count"].clip(min=1)
    base = 1 / count[rows]
    z = {}
    audit = {}
    earlier = "onset_silent" if t["delay"] else "old_silent"
    for name in [
        earlier,
        "old",
        "silent",
        "motion",
        "timing",
        "listener",
        "early",
        "delay",
        "rotate",
        "wrong",
        "update",
    ] + (["onset"] if t["delay"] else []):
        raw, team = features(t, name)
        rates = ridge(team, y, t["count"] > 0, t["group"], t["folds"], 64, True)
        mu = np.add.reduceat(raw * m[:, None], start, axis=0) / count[:, None]
        fit = m & t["targets"]["reply"][rows]
        shares = ridge(raw - mu[rows], (t["chosen"] - base)[:, None], fit, t["group"][rows], t["folds"], 25)
        for split, a in rates.items():
            a = np.clip(a, 1e-7, 1)
            a[:, 1:] = np.minimum(a[:, 1:], a[:, :1])
            a[:, 3] = np.minimum(a[:, 1:4].min(1), a[:, 3])
            a[:, 5] = a[:, 3:6].min(1)
            roles = {name: (base + shares[split][:, 0]).clip(0.005, 1)}
            if name == "update":
                roles.update(uniform=base, close=t["now"]["spacing"][:, 1] + 0.005)
            for model, val in roles.items():
                val = val * m
                share = val / np.add.reduceat(val, start)[rows].clip(min=1e-6)
                p = np.zeros((len(y), 5, y.shape[1]))
                p[rows, t["slot"][t["h"]] % 5] = share[:, None] * a[rows]
                z[split, model] = p
                if model == earlier:
                    audit[split] = a, share
                if model == "silent":
                    prev, old_share = audit[split]
                    for lab, dist, prob in [("rate_only", old_share, a), ("choice_only", share, prev)]:
                        tmp = np.zeros_like(p)
                        tmp[rows, t["slot"][t["h"]] % 5] = dist[:, None] * prob[rows]
                        z[split, lab] = tmp
    return z


def loss(p, target, helper):
    other = 1 - p.sum(1)
    correct = np.where(target, p[np.arange(len(p)), helper % 5], other)
    score = (p * p).sum(1) + other**2 + 1 - 2 * correct
    hit = target & (helper % 5 == p.argmax(1))
    return score, hit


def calls(t, p, task, model, y, hit, out):
    key = t["r"] * 2 + t["side"]
    best = p.max(1)
    for threshold in [0.10, 0.20, 0.30, 100]:
        ids = np.flatnonzero((best >= threshold) & t["unique"])
        if threshold == 100:
            order = np.lexsort((t["when"], -best, key))
            ids = order[np.unique(key[order], return_index=True)[1]]
            ids = ids[np.argsort(-best[ids], kind="stable")[:100]]
        else:
            ids = ids[np.lexsort((t["when"][ids], key[ids]))]
            ids = ids[np.unique(key[ids], return_index=True)[1]]
        if not len(ids):
            continue
        yes = ids[hit[ids]]
        lead = t["lead"][yes]
        out.append(
            dict(
                delay=t["delay"],
                split="strict",
                model=model,
                task=task,
                subset="calls",
                threshold=threshold,
                n=len(ids),
                correct=len(yes),
                expected=best[ids].sum(),
                miss=len(ids) - len(yes),
                other=np.sum(y[ids] & ~hit[ids]),
                lead=np.median(lead) / 64 if len(yes) else np.nan,
                second=np.sum(lead >= 64),
                fresh=t["late"][yes].sum(),
            )
        )
    if model != "update" or task != "both":
        return
    for reason, sel in (("fresh", hit & t["late"]), ("high", hit), ("miss", ~hit)):
        ids = np.where(sel)[0]
        if not len(ids):
            continue
        j = ids[np.argmax(best[ids])]
        print(
            t["delay"],
            reason,
            t["frame"].iloc[j]["map"],
            t["r"][j],
            t["when"][j] - t["delay"],
            "oldage",
            t["injury"][j],
            "source victim call",
            slot(t["source"][j]),
            slot(t["victim"][j]),
            slot(5 * t["side"][j] + p[j].argmax()),
            round(best[j], 3),
            "helper",
            slot(t["helper"][j]),
            "vdead shot reply sdead hdead",
            [
                int(t[k][j] - t["injury"][j]) if t[k][j] != 999 else None
                for k in ("v_dead", "shot_at", "reply", "s_dead", "h_dead")
            ],
            flush=True,
        )


def score(t, z, out):
    earlier = "onset_silent" if t["delay"] else "old_silent"
    for j, (task, y) in enumerate(t["targets"].items()):
        for split in t["folds"]:
            p = z[split, "update"][:, :, j]
            score, hit = loss(p, y, t["helper"])
            for (s, model), bank in z.items():
                if s != split:
                    continue
                if model in (earlier, "rate_only", "choice_only"):
                    if task not in ("reply", "both", "clean"):
                        continue
                    fresh = z[s, "silent"][:, :, j]
                    before, oldhit = loss(bank[:, :, j], y, t["helper"])
                    after, newhit = loss(fresh, y, t["helper"])
                    gain = before - after
                    out.append(
                        dict(
                            delay=t["delay"],
                            split=s,
                            task=task,
                            subset="all",
                            model="silent",
                            ref=model,
                            n=len(y),
                            events=y.sum(),
                            old=before.mean(),
                            score=after.mean(),
                            gain=gain.mean(),
                            previous=oldhit.sum(),
                            correct=newhit.sum(),
                            expected=fresh.sum(),
                            **stats(t["frame"], gain),
                        )
                    )
                    continue
                if split == "strict" and model in ("update", "old", "silent", "onset") and task in ("both", "reply"):
                    calls(t, bank[:, :, j], task, model, y, loss(bank[:, :, j], y, t["helper"])[1], out)
                if model == "update":
                    continue
                if model not in ("old", "onset", "silent") and (split != "strict" or task not in ("both", "reply")):
                    continue
                other = bank[:, :, j]
                old, prev = loss(other, y, t["helper"])
                subsets = {"all": np.ones(len(y), bool)}
                if split == "strict" and model in ("old", "onset") and task in ("both", "reply"):
                    dead = t["now"]["dead"][t["vic"]]
                    subsets.update(
                        unique=t["unique"],
                        choice=t["count"] >= 2,
                        lethal=dead,
                        alive=~dead,
                        soon=t["injury"] <= 16,
                        later=t["injury"] > 32,
                    )
                for scope, m in subsets.items():
                    gain = old[m] - score[m]
                    out.append(
                        dict(
                            delay=t["delay"],
                            split=s,
                            task=task,
                            subset=scope,
                            model="update",
                            ref=model,
                            n=m.sum(),
                            events=y[m].sum(),
                            old=old[m].mean(),
                            score=score[m].mean(),
                            gain=gain.mean(),
                            previous=prev[m].sum(),
                            correct=hit[m].sum(),
                            expected=p[m].sum(),
                            **stats(t["frame"].loc[m], gain),
                        )
                    )


def main():
    data = harvest()
    base = None
    out = []
    for delay in (0, 16):
        t = cohort(data, delay)
        prepare(t, base)
        score(t, forecast(t), out)
        base = t
    pd.DataFrame(out).to_csv(OUT / "dolomitecue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
