"""Sapphire. Does an injury to a leading team herald a tie and a lead change?

Development only. Fresh nonfatal preplant firearm injuries to a team
with exactly one more live player than its opponent. Shooter and victim
alive at the end of this tick. Keep all impact clocks, even if the
round ends immediately. Same eligibility as Refugegrid. A second read
at +16 ticks requires the round still live without intervening losses.
Both forecasts stop at +192 from impact or round end, whichever comes
first. A match can have multiple overlapping windows.

First, do casualties on the first death tick make the sides even? If
not, or there are none, score No_tie. If yes, forecast the first lead
after this equalizer, ignoring later ties. Hold if no lead, Regain if
the original leading side leads again, Swing if its opponents now lead.
Group simultaneous deaths before comparing rosters, including utility,
friendly and self deaths. No assumption the injured player dies first.
A reply is a Regain in which the equalizing gun killer is killed by
an opposing bullet on the second decisive tick. Slot labels require a
unique opposing gun death on that tick. No future events, poses, plant
state or remaining duration are used in prediction.

Fixed primary: at impact on strict held folds, four-state summed Brier
for Motion vs Static. Forecast first tie, subsequent lead conditional on
a tie, then its direction conditional on a lead. Fit on the appropriate
training rows but integrate over all branches on held clocks. Positive
gain reduces loss. Refits reuse the same development matches. Series
intervals bootstrap whole series holding predictions fixed. Each model
uses logistic ridge 80 with training-only scaling and clipping at six.
First restricts evaluation to the first eligible injury per round.

Static includes equipment, health, time, aim, displacement, smoke and
current sight, plus recent shots, steps and firearm damage. Motion
adds Quartz simultaneous wall-clipped projections at +16,32,48,64 with
aim, stance and smoke held. Use present survivor set, plus a hypothetical
scenario excluding the wounded player to estimate remaining exposure and
overlap. These are geometric approximations and spectator-only risk cues.
They cannot establish what was seen or heard, intention or causality.

All other tests exploratory. Back negates velocity. Wrong reassigns
projected links across live teammates without changing original features.
Lag replaces the previous quarter second of cue events with the preceding
quarter. Stale refits the original projections for still-active clocks.
Entry refreshes the first hazard only and Follow the subsequent two.
Direct forecasts each lead direction by itself. Conditional rows score
only actual ties with forecasts already computed for all clocks. Late
requires 64 ticks of lead after forecast, with earlier leads as misses.
For the +16 read, forecast lead is always counted from that update.
Named forecasts the gun killer on the regain tick before the tie.
Fit a choice among live players on the leading side conditional on a
nameable regain. Multiply by forecast regain probability and the fold
training fraction nameable to score all clocks, including no tie as null.
Base uses static assignment and static lead probabilities. Static, Back
and Wrong in the Named rows use Motion lead probabilities so only the
assignment changes. Entry in Named substitutes a static probability
of the initial tie only. Choice scores assignment on true eligible cases.
Heading appends projected aim ignoring all obstacles and smoke, keeping
opponents at their own projected locations as well. Rich adds wall-clipped
Motion to Heading. This follow-up tests whether the gain reflects little
more than angular velocity. Win forecasts a round win by the original
leader, averaging held branch forecasts against a train-only logistic
fit conditional on those four outcomes and Motion features. Direct uses
the same inputs with no branch conditioning. Reverse swaps the final two
masses for pricing. No causal interpretation is justified.

First-threshold calls per round prefer higher probability then lower
slots on ties. Volume100 sets thresholds retrospectively by round peaks.
Mean lead and median lead in seconds refer only to correct calls.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from magnoliacue16 import aim as facing
from magnoliacue16 import dot, unit
from quartzcue16 import SLOT, paths, slot
from quincecue16 import odds
from redbudcue16 import identity
from refugegrid16 import read
from teakcue16 import stats


def cohort():
    z = read()
    x = z["x"]
    np.testing.assert_array_equal(z["off"][[1, 2, 5, 7]], [-32, -16, 0, 16])
    a, b = z["i"], z["j"]
    idx = np.arange(len(a))
    alive = x[:, 5, :, 5] > 0
    count = alive.reshape(-1, 2, 5).sum(2)
    use = alive[idx, a] & alive[idx, b] & (count[idx, b // 5] == count[idx, a // 5] + 1)
    t = {k: v[use] for k, v in z.items() if k != "off"}
    t["live"] = alive[use]
    assert len(t["r"]) == 1840
    d = development()[0].iloc[t["r"]].reset_index(drop=True)
    d["seconds"] = (t["tick"] - t["start"]) / 64
    t["frame"] = d
    with np.load(OUT / "islegrid-local.npz") as f:
        h = np.searchsorted(f["r"], t["r"])
        np.testing.assert_array_equal(f["r"][h], t["r"])
        t["folds"] = {s: (f[s + "_train"][:, h], f[s + "_test"][:, h]) for s in ("strict", "maps", "teams", "extra")}
    t["group"] = d.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    t["won"] = d.win.to_numpy() == (t["j"] < 5)
    return t


def outcomes(t):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    n = len(t["r"])
    audio = np.zeros((n, 3, 10, 5))
    rows = []
    for k, (r, cut, a, b) in enumerate(zip(t["r"], t["tick"], t["i"], t["j"], strict=True)):
        l, h = np.searchsorted(ev[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, hp = ev[l:h].T
        dt = tick - cut
        death = (kind == 1) & (j >= 0)
        live = t["live"][k]
        np.testing.assert_array_equal(np.bincount(j[death & (dt <= 0)], minlength=10), ~live)
        opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
        hit = opp & (kind == 0) & (hp > 0)
        assert (hit & (dt == 0) & (i == a) & (j == b)).any()
        for u, age in enumerate([-16, 0, 16]):
            pre = (dt <= age) & (dt > age - 16)
            for q, (mask, who) in enumerate(
                [
                    ((kind == 2) & (gun == 1) & (i >= 0), i),
                    ((kind == 3) & (i >= 0), i),
                    (hit, i),
                    (hit, j),
                    (hit & (j == a), i),
                ]
            ):
                audio[k, u, :, q] = np.bincount(who[mask & pre], minlength=10)
        ahead = death & (dt > 0) & (dt <= min(192, t["remaining"][k]))
        first = dt[ahead].min(initial=999)
        state = 1 + np.bincount(dt[ahead], weights=np.where(j[ahead] // 5 == b // 5, -1, 1), minlength=193).cumsum()
        tie = first < 999 and state[first] == 0
        later = np.flatnonzero((state != 0) & (np.arange(193) > first))
        second = later[0] if tie and len(later) else 999
        result = 0 if not tie else 1 if second == 999 else 2 if state[second] > 0 else 3

        def named(at, ahead=ahead, dt=dt, i=i, j=j, opp=opp):
            sel = ahead & (dt == at)
            return (i[sel].item(), j[sel].item()) if sel.sum() == 1 and opp[sel].item() else (-1, -1)

        src, dst = named(first)
        who, lost = named(second)
        reply = result == 2 and src >= 0 and src == lost
        rows.append((first, second, result, src, dst, who, lost, reply, state[-1]))
    keys = ["first", "second", "result", "src", "dst", "who", "lost", "reply", "end"]
    t.update(dict(zip(keys, np.asarray(rows, dtype=int).T, strict=True)), audio=audio)
    print(
        "cohort",
        len(rows),
        np.bincount(t["result"]),
        "rounds",
        len(np.unique(t["group"])),
        "replies",
        sum(t["reply"]),
        flush=True,
    )


def features(t, idx, u):
    x = t["x"][idx, 5 + 2 * u]
    past = t["x"][idx, 2 + 3 * u]
    live = t["live"][idx]
    np.testing.assert_array_equal(x[:, :, 5] > 0, live)
    assert np.all(past[:, :, 5][live] > 0)
    n = len(x)
    frame = t["frame"].iloc[idx].reset_index(drop=True)
    frame["seconds"] += u / 4
    r = np.arange(n)
    pair = np.stack([past, past, x, x], axis=1)
    rays = paths({"grid": pair}, {"h": r, "frame": frame, "risk": np.ones((n, 1), bool)})[:, 0]
    a = t["i"][idx]
    b = t["j"][idx]
    front = (b[:, None] // 5 == SLOT // 5) & live
    behind = (~front) & live
    helps = front & (b[:, None] != SLOT)
    others = behind & (a[:, None] != SLOT)
    dist = np.linalg.norm(x[:, :, :3] - x[r, a, None, :3], axis=2)
    near = np.exp(-dist / 650)
    hp = x[:, :, 5] / 100
    speed = np.linalg.norm(x[:, :, :2] - past[:, :, :2], axis=2)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    aim = x[:, :, 3:5] - past[:, :, 3:5]
    turn = np.linalg.norm((aim + 180) % 360 - 180, axis=2)
    fields = x[:, :, [5, 6, 7, 8, 9, 14]]

    def team(mask):
        return np.c_[np.einsum("ijk,ij->ik", fields, mask), (speed * mask).max(1), (ready * mask).sum(1)]

    def actor(side):
        return np.c_[fields[r, side], speed[r, side], turn[r, side], ready[r, side]]

    roster = np.c_[
        front.sum(1),
        b < 5,
        frame.seconds.to_numpy(),
        t["dmg"][idx],
        near[r, b],
        (near * helps).max(1),
        actor(a),
        actor(b),
        team(helps),
        team(others),
        hp[r, b] * ready[r, b],
        (x[:, :, 13] > 0).any(1),
    ]

    def cues(k):
        c = t["audio"][idx, k]
        return np.c_[
            c[r, a, :4], c[r, b, :4], np.einsum("ijk,ij->ik", c, helps), np.einsum("ijk,ij->ik", c[:, :, :4], others)
        ]

    def risk(lines):
        visible, aimed, raw = np.moveaxis(lines, -1, 0)
        valid = 0.3 * raw + 0.7 * aimed
        p = valid[r, :, a, b]
        q = valid[r, :, b, a]
        h = valid[r, :, :, a] * helps[:, None, :]
        cover = visible[r, :, :, a] * helps[:, None, :]
        # Who can return fire if the wounded player is no longer there?
        attacking = valid * helps[:, None, :, None]
        defending = valid * helps[:, None, None, :]
        peak = attacking.max((2, 3))
        danger = defending.max((2, 3))
        support = attacking.sum(2) - attacking.max(2)
        cross = defending.sum(2) - defending.max(2)
        line = visible[r, :, a, b]
        return np.c_[
            line.mean(1),
            p.mean(1),
            q.mean(1),
            p.max(1),
            q.max(1),
            valid[r, :, :, b].max((1, 2)),
            (valid[r, :, :, b] * others[:, None, :]).max((1, 2)),
            cover.max((1, 2)),
            h.max((1, 2)),
            h.sum(2).mean(1),
            peak.mean(1),
            danger.mean(1),
            support.max((1, 2)),
            cross.max((1, 2)),
            (peak - danger).max(1),
            (h * (1 - defending.max(2))).max((1, 2)),
            (h * hp[:, None, :]).max((1, 2)),
            (h * p[:, :, None]).max((1, 2)),
            (danger * p).max(1),
        ]

    peer = np.broadcast_to(SLOT, (n, 10)).copy()
    for side in [front, behind]:
        rr, col = np.where(side)
        m = side.sum(1)
        peer[rr, col] = col[m.cumsum()[rr] - m[rr] + side.cumsum(1)[rr, col] % m[rr]]
    forward = rays[:, 1:5]
    other = forward[
        r[:, None, None, None], np.arange(4)[None, :, None, None], peer[:, None, :, None], peer[:, None, None, :]
    ]
    static = risk(rays[:, :1])[:, [0, 1, 2, *range(5, 19)]]
    motion = risk(forward)
    core = np.c_[roster, static]
    base = np.c_[core, cues(u + 1)]

    def perspective(lines):
        clear, armed, look = np.moveaxis(lines, -1, 0)
        path = armed[r, :, :, a]
        danger = armed.swapaxes(2, 3)
        return np.stack(
            [
                clear[r, :, :, a].mean(1),
                path.max(1),
                look[r, :, :, a].mean(1),
                danger[r, :, :, a].max(1),
                armed.max((1, 3)),
                danger.max((1, 3)),
                (path * (1 - danger.max(3))).max(1),
                (armed * (1 - danger)).max((1, 3)),
            ],
            2,
        )

    distance = np.linalg.norm(x[:, :, :3] - x[r, b, None, :3], axis=2)
    local = np.concatenate(
        [
            fields,
            t["audio"][idx, u + 1],
            np.stack([b[:, None] == SLOT, speed, turn, near, np.exp(-distance / 500)], 2),
            perspective(rays[:, :1]),
        ],
        2,
    )
    actor = {
        k: np.concatenate([local, perspective(v)], 2)
        for k, v in (("motion", forward), ("back", rays[:, 5:]), ("wrong", other))
    }
    actor["static"] = local

    # Heading-only control removes all occlusion, leaving current state unchanged.
    v = x[:, :, :3] - past[:, :, :3]
    v[:, :, 2] = 0
    v *= 62.5 / np.linalg.norm(v, axis=2, keepdims=True).clip(min=62.5)
    d = x[:, None, :, :3] + v[:, None] * np.arange(1, 5, dtype="f")[None, :, None, None]
    eye = d.copy()
    eye[:, :, :, 2] += 64 - 18 * x[:, None, :, 11]
    d[:, :, :, 2] += 45 - 14 * x[:, None, :, 11]
    delta = d[:, :, None, :, :] - eye[:, :, :, None, :]
    angle = np.arccos(dot(facing(x)[:, None, :, None, :], unit(delta)).clip(-1, 1))
    opp = live[:, :, None] & live[:, None, :] & (SLOT[:, None] // 5 != SLOT[None, :] // 5)
    fov = np.exp(-np.rad2deg(angle) / 15) * opp[:, None]
    free = np.stack((np.broadcast_to(opp[:, None], fov.shape), fov * ready[:, None, :, None], fov), axis=-1)
    extended = np.concatenate([local, perspective(free)], 2)
    actor["heading"] = extended
    actor["rich"] = np.concatenate([extended, perspective(forward)], 2)
    extra = risk(free)
    return actor, dict(
        heading=np.c_[base, extra],
        rich=np.c_[base, extra, motion],
        static=base,
        motion=np.c_[base, motion],
        back=np.c_[base, risk(rays[:, 5:])],
        wrong=np.c_[base, risk(other)],
        lag=np.c_[core, cues(u), motion],
        blind=np.c_[roster, cues(u + 1)],
        nocue=np.c_[core, motion],
    )


def fit(t, idx, u, x, split):
    result = t["result"][idx]
    tied = result > 0
    has_lead = result >= 2
    train, test = (v[:, idx] for v in t["folds"][split])
    held = test.any(0)
    assert test.sum() == held.sum()
    n = len(idx)
    ans = t["second"][idx] - u * 16
    models = {
        k: v.astype(float)
        for k, v in x.items()
        if split == "strict" or k in ("static", "motion", "stale", "back", "heading", "rich")
    }
    bank = {}
    terms = {}
    for key, v in models.items():
        heads = np.zeros((n, 3))
        delayed = np.zeros((n, 2))
        direct = np.zeros((n, 2))
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            assert not (a & b).any()
            heads[b, 0] = odds(v, a, b, tied)
            heads[b, 1] = odds(v, a & tied, b, has_lead)
            heads[b, 2] = odds(v, a & has_lead, b, result == 2)
            if key in ("static", "motion"):
                for k in (0, 1):
                    qual = result == 2 + k
                    delayed[b, k] = odds(v, a & qual, b, ans >= 64)
                    direct[b, k] = odds(v, a, b, qual)
        terms[key] = heads
        if key in ("static", "motion"):
            bank["late_" + key] = delayed
            bank["direct_" + key] = direct
    terms["entry"] = np.c_[terms["motion"][:, 0], terms["static"][:, 1:]]
    terms["follow"] = np.c_[terms["static"][:, 0], terms["motion"][:, 1:]]
    for key, (tie, act, direction) in ((key, h.T) for key, h in terms.items()):
        bank[key] = np.c_[1 - tie, tie * (1 - act), tie * act * direction, tie * act * (1 - direction)]
        np.testing.assert_allclose(bank[key].sum(1), 1)
        if key in ("static", "motion"):
            bank["late_" + key] *= bank[key][:, 2:]
    return held, bank


def score(t, idx, u, held, bank, split, rows):
    frame = t["frame"].iloc[idx].reset_index(drop=True)
    result = t["result"][idx]
    when = t["second"][idx] - u * 16
    late = np.where(when >= 64, result, 0)
    group = t["group"][idx]
    calls = np.unique(group, return_index=True)[1]
    first = np.zeros(len(idx), bool)
    first[calls] = True
    actual = np.eye(4)[result]

    def losses(key):
        law = bank[key]
        after = law[:, 1:] / (1 - law[:, :1]).clip(min=1e-12)
        error = law - actual
        out = dict(
            chain=(error**2).sum(1),
            tie=error[:, 0] ** 2,
            regain=error[:, 2] ** 2,
            swing=error[:, 3] ** 2,
            conditional=((after - actual[:, 1:]) ** 2).sum(1),
            nll=-(actual * np.log(law.clip(min=1e-12))).sum(1),
        )
        if key in ("static", "motion"):
            for k, label in enumerate(("regain", "swing")):
                out["late_" + label] = (bank["late_" + key][:, k] - (late == k + 2)) ** 2
        return out

    for ref, key in [(k, "motion") for k in bank if "_" not in k and k != "motion"] + [
        ("static", "back"),
        ("heading", "rich"),
    ]:
        if key not in bank:
            continue
        base = losses(ref)
        new = losses(key)
        for task in base:
            if task not in new or (task not in ("chain", "conditional") and ref not in ("static", "stale")):
                continue
            for scope, mask in [("all", held), ("first", held & first)]:
                if scope == "first" and (ref != "static" or key != "motion" or task != "chain"):
                    continue
                m = mask & ((result > 0) if task == "conditional" else True)
                a, b = base[task][m], new[task][m]
                rec = dict(
                    task=task,
                    age=16 * u,
                    scope=scope,
                    model=key,
                    ref=ref,
                    split=split,
                    n=len(a),
                    ties=(result[m] > 0).sum(),
                    regain=(result[m] == 2).sum(),
                    swing=(result[m] == 3).sum(),
                    base=a.mean(),
                    score=b.mean(),
                    gain=(a - b).mean(),
                    **stats(frame.loc[m], a - b),
                )
                rows.append(rec)
                if (
                    task == "chain"
                    and scope == "all"
                    and (ref in ("static", "stale") or split == "strict")
                    and key == "motion"
                ):
                    print(
                        split,
                        u * 16,
                        ref,
                        len(a),
                        *[round(rec[k], 6) for k in ("base", "score", "gain", "series_low", "series_high")],
                        flush=True,
                    )
    for k, label in enumerate(("regain", "swing")):
        for base, comparison in (("static", "motion"), ("motion", "motion")):
            p = bank["direct_" + base][:, k]
            q = bank[comparison][:, 2 + k]
            obs = result == 2 + k
            a = ((obs - p) ** 2)[held]
            b = ((obs - q) ** 2)[held]
            rows.append(
                dict(
                    task=label,
                    age=16 * u,
                    scope="all",
                    model=comparison,
                    ref="direct_" + base,
                    split=split,
                    n=len(a),
                    base=a.mean(),
                    score=b.mean(),
                    gain=(a - b).mean(),
                    **stats(frame.loc[held], a - b),
                )
            )
    for k, tag in enumerate(("no_tie", "hold", "regain", "swing")):
        m = held & (result == k)
        z = idx[m]
        rows.append(
            dict(
                task="branch",
                age=16 * u,
                scope=tag,
                split=split,
                n=len(z),
                wins=t["won"][z].sum(),
                rate=t["won"][z].mean(),
                harmed=(t["dst"][z] == t["j"][z]).sum(),
                original=(t["src"][z] == t["i"][z]).sum(),
                reply=t["reply"][z].sum(),
                led_end=(t["end"][z] > 0).sum(),
                behind_end=(t["end"][z] < 0).sum(),
            )
        )


def named(t, idx, u, held, bank, actor, split, rows):
    n = len(idx)
    frame = t["frame"].iloc[idx].reset_index(drop=True)
    group = t["group"][idx]
    former = t["j"][idx] // 5
    ok = (former[:, None] == SLOT // 5) & t["live"][idx]
    who = t["who"][idx]
    labels = (t["result"][idx] == 2) & (who >= 0)
    known = t["result"][idx] == 2
    assert ok[labels, who[labels]].all()
    data = dict(yes=labels, outcome=who, ok=ok)
    train, test = (v[:, idx] for v in t["folds"][split])
    pool = {}
    nameable = np.zeros(n)
    for key, x in actor.items():
        ans = np.zeros((n, 10))
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            nameable[b] = labels[a].sum() / known[a].sum()
            ans[b] = identity(x, a, b, data)
        pool[key] = ans
    elapsed = t["second"][idx] - u * 16
    law = {name: bank["motion"][:, 2, None] * nameable[:, None] * p for name, p in pool.items()}
    law["base"] = bank["static"][:, 2, None] * nameable[:, None] * pool["static"]
    law["entry"] = bank["follow"][:, 2, None] * nameable[:, None] * pool["motion"]
    y = np.eye(11)[np.where(labels, who, 10)]

    def metrics(p):
        full = np.c_[p, 1 - p.sum(1)]
        q = p / p.sum(1, keepdims=True).clip(min=1e-12)
        return dict(named=((full - y) ** 2).sum(1), choice=((q - y[:, :10]) ** 2).sum(1))

    for ref, method in [(s, "motion") for s in law if s != "motion"] + [("heading", "rich")]:
        test_score = metrics(law[method])
        top = law[method].argmax(1)
        p = law[ref]
        for task, val in metrics(p).items():
            if task == "choice" and ref in ("base", "entry"):
                continue
            m = held & labels if task == "choice" else held
            a = val[m]
            b = test_score[task][m]
            actual = m & labels
            rec = dict(
                task=task,
                split=split,
                age=16 * u,
                model=method,
                ref=ref,
                scope="all",
                n=m.sum(),
                events=actual.sum(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                correct=(top[actual] == who[actual]).sum(),
                ref_correct=(p[actual].argmax(1) == who[actual]).sum(),
                **stats(frame.loc[m], a - b),
            )
            rows.append(rec)
            if split == "strict" and method == "motion":
                print(
                    "named",
                    16 * u,
                    task,
                    ref,
                    m.sum(),
                    rec["correct"],
                    rec["ref_correct"],
                    *[round(rec[f], 6) for f in ("gain", "series_low", "series_high")],
                    flush=True,
                )
    for key in ("base", "motion"):
        p = law[key]
        prob = p.max(1)
        pred = p.argmax(1)
        good = (pred == who) & labels
        for level in (0.1, 0.2, 0.25, 0.30, 0.35, 0.40, 0.50):
            a = np.flatnonzero(held & (prob >= level))
            if not len(a):
                continue
            order = a[np.lexsort((t["j"][idx[a]], t["i"][idx[a]], -prob[a], t["tick"][idx[a]], group[a]))]
            ids = order[np.unique(group[order], return_index=True)[1]]
            hit = ids[good[ids]]
            rows.append(
                dict(
                    task="call",
                    scope="name",
                    age=16 * u,
                    split=split,
                    model=key,
                    n=len(ids),
                    events=len(hit),
                    false=len(ids) - len(hit),
                    wrong_actor=(labels[ids] & ~good[ids]).sum(),
                    forecast=prob[ids].mean(),
                    threshold=level,
                    rate=good[ids].mean(),
                    lead=elapsed[hit].mean() / 64 if len(hit) else np.nan,
                    late=(elapsed[hit] >= 64).sum(),
                    reply=t["reply"][idx[hit]].sum(),
                    wins=t["won"][idx[hit]].sum(),
                )
            )
            if key == "motion" and split == "strict" and level == 0.2:
                high = ids[np.argsort(-prob[ids])]
                for flag in [good & (elapsed >= 64), ~good & labels, ~good & ~labels]:
                    peak = high[flag[high]]
                    if len(peak):
                        k = peak[0]
                        z = idx[k]
                        rec = frame.iloc[k]
                        print(
                            "player",
                            16 * u,
                            rec.demo,
                            rec["round"],
                            t["r"][z],
                            t["tick"][z],
                            rec.seconds + u / 4,
                            slot(t["i"][z]),
                            slot(t["j"][z]),
                            t["dmg"][z],
                            slot(pred[k]),
                            round(prob[k], 4),
                            round(law["base"][k, pred[k]], 4),
                            round(bank["motion"][k, 2], 4),
                            "result",
                            t["result"][z],
                            t["first"][z],
                            slot(t["src"][z]),
                            slot(t["dst"][z]),
                            t["second"][z],
                            slot(t["who"][z]),
                            slot(t["lost"][z]),
                            "former_won",
                            t["won"][z],
                            flush=True,
                        )


def win(t, idx, u, held, bank, mat, split, rows):
    label = t["won"][idx]
    result = t["result"][idx]
    actual = np.eye(4)[result]
    n = len(idx)
    train, test = (v[:, idx] for v in t["folds"][split])
    value = np.zeros((n, 4))
    base = np.zeros(n)
    x = mat["motion"].astype(float)
    for a, b in zip(train, test, strict=True):
        if not b.any():
            continue
        base[b] = odds(x, a, b, label)
        training = np.c_[x[a], actual[a]]
        queries = np.c_[np.repeat(x[b], 4, axis=0), np.tile(np.eye(4), (b.sum(), 1))]
        f = np.r_[training, queries]
        y = np.r_[label[a], np.zeros(len(queries))]
        keep = np.arange(len(y)) < a.sum()
        value[b] = odds(f, keep, ~keep, y).reshape(-1, 4)

    def price(law):
        return (law * value).sum(1)

    motion = price(bank["motion"])
    options = dict(
        direct=base,
        static=price(bank["static"]),
        entry=price(bank["entry"]),
        follow=price(bank["follow"]),
        back=price(bank["back"]),
        reverse=price(bank["motion"][:, [0, 1, 3, 2]]),
    )
    for ref, p in options.items():
        a = (p[held] - label[held]) ** 2
        b = (motion[held] - label[held]) ** 2
        rows.append(
            dict(
                task="win",
                split=split,
                age=u * 16,
                scope="all",
                model="motion",
                ref=ref,
                n=len(a),
                rate=label[held].mean(),
                forecast=motion[held].mean(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                **stats(t["frame"].iloc[idx[held]], a - b),
            )
        )


def alerts(t, idx, u, held, bank, split, rows):
    group = t["group"][idx]
    result = t["result"][idx]
    early = t["second"][idx] - u * 16 < 64
    stats_here = t["frame"].iloc[idx]
    for model in ("motion", "static"):
        p = bank[model]
        for tag, prob, y, levels in [
            ("tie", 1 - p[:, 0], result > 0, (0.50, 0.60, 0.70, 0.80, 0.90)),
            ("regain", p[:, 2], result == 2, (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)),
            ("swing", p[:, 3], result == 3, (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)),
            ("late_regain", bank["late_" + model][:, 0], (result == 2) & ~early, (0.08, 0.12, 0.16, 0.20, 0.25, 0.30)),
            ("late_swing", bank["late_" + model][:, 1], (result == 3) & ~early, (0.05, 0.10, 0.15, 0.20)),
        ]:
            when = (t["first"] if tag == "tie" else t["second"])[idx] - 16 * u
            if split == "strict":
                for level in np.arange(10) / 10:
                    use = held & (prob >= level) & (prob < level + 0.1)
                    if use.any():
                        rows.append(
                            dict(
                                task="calibration",
                                split=split,
                                age=16 * u,
                                model=model,
                                scope=tag,
                                threshold=level,
                                n=use.sum(),
                                events=y[use].sum(),
                                forecast=prob[use].mean(),
                                rate=y[use].mean(),
                            )
                        )
            places = np.zeros(1 + group.max())
            np.maximum.at(places, group[held], prob[held])
            q100 = np.sort(places)[-100]
            for cut in [*levels, q100]:
                scope = "volume100" if cut == q100 else "call"
                a = np.flatnonzero(held & (prob >= cut))
                if not len(a):
                    continue
                order = a[np.lexsort((t["j"][idx[a]], t["i"][idx[a]], -prob[a], t["tick"][idx[a]], group[a]))]
                m = order[np.unique(group[order], return_index=True)[1]]
                good = m[y[m]]
                n = len(good)
                rows.append(
                    dict(
                        task=scope,
                        split=split,
                        age=16 * u,
                        model=model,
                        scope=tag,
                        threshold=cut,
                        n=len(m),
                        events=n,
                        false=len(m) - n,
                        rate=y[m].mean(),
                        forecast=prob[m].mean(),
                        ties=(result[m] > 0).sum(),
                        regain=(result[m] == 2).sum(),
                        swing=(result[m] == 3).sum(),
                        lead=np.mean(when[good]) / 64 if n else np.nan,
                        median=np.median(when[good]) / 64 if n else np.nan,
                        late=(when[good] >= 64).sum(),
                        reply=t["reply"][idx[good]].sum(),
                        wins=t["won"][idx[good]].sum(),
                    )
                )
                if split == "strict" and model == "motion" and scope == "volume100" and tag in ("regain", "swing"):
                    top = m[np.argsort(-prob[m])]
                    for sel in ((when >= 64) & y, ~y):
                        pick = top[sel[top]]
                        if not len(pick):
                            continue
                        k = pick[0]
                        z = idx[k]
                        rec = stats_here.iloc[k]
                        print(
                            "example",
                            u * 16,
                            tag,
                            rec.demo,
                            rec["round"],
                            t["r"][z],
                            t["tick"][z],
                            rec.seconds + u / 4,
                            slot(t["i"][z]),
                            slot(t["j"][z]),
                            t["dmg"][z],
                            p[k].round(4),
                            bank["static"][k].round(4),
                            "result",
                            result[k],
                            t["first"][z],
                            slot(t["src"][z]),
                            slot(t["dst"][z]),
                            t["second"][z],
                            slot(t["who"][z]),
                            slot(t["lost"][z]),
                            "former_won",
                            t["won"][z],
                            flush=True,
                        )


def main():
    t = cohort()
    outcomes(t)
    rows = []
    prior = None
    for u in (0, 1):
        idx = np.flatnonzero((t["first"] > 16) & (t["remaining"] > 16)) if u else np.arange(len(t["r"]))
        actor, mat = features(t, idx, u)
        if u:
            mat["stale"] = prior[idx]
        else:
            prior = mat["motion"]
        for split in t["folds"]:
            held, bank = fit(t, idx, u, mat, split)
            score(t, idx, u, held, bank, split, rows)
            alerts(t, idx, u, held, bank, split, rows)
            named(t, idx, u, held, bank, actor, split, rows)
            win(t, idx, u, held, bank, mat, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "sapphirecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
