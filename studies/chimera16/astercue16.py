"""Aster. Who trades the killer or falls to the same opponent?

Development only. Start with Zinnia's 2,412 distinct kills arising
after an outside player's shot at a new line. Not necessarily the
first kill of a round. Keep the most recent qualifying first shot
per death. Use arguments 0 1, 1 2, 2 3, 3 4 to build local anonymous
shards of exact poses. No arguments reads these shards for scoring.

Fixed primary at +16 ticks after the kill. Keep a clock if the round
is running, the killer and an opponent are alive, and no subsequent
opposing gun death involving that killer has already occurred.
Forecast the next such death through +128 from the original kill.
Name the opponent and role, Trade if they kill the killer, Repeat
if the killer kills them. Null includes no event or a simultaneous
tie. The horizon thus has 112 ticks remaining at the primary cutoff.
Compare Team to Retained, strict 21-state summed Brier. Positive gain
lowers loss. Other landmarks and controls are exploratory.

Train event probability, helper softmax given an event and direction
given each potential helper with ridge 80, 80, 100. All held forecasts
integrate over possible helpers. Given_role evaluates direction with
the actual helper known as a diagnostic. Keep emitted firearms and steps,
HP events and updated roster fixed in all main visual comparisons.
Retained uses poses at the prior shot, with no scope or flash state
there. Kill substitutes the kill tick. Pose uses exact current aim,
walls, smoke and flash proxies, gear and rival angles. Team adds
quarter-second movement, aim and sight changes and proximity to
step or firearm emitters. Wrong cycles updated state among helpers.
Old_aim freezes yaw and pitch at death, Unmasked opens the nominal
smoke and flash masks for sight while retaining utility flags, Old_line
reuses death rays and angles. All three exclude motion terms.
Silent drops steps and discharge cues, keeps damage. No_step drops
step information. Old_clock, Old_name and Old_role substitute only
the corresponding Retained probabilities in Team. Duel changes only
the role model to compact pair differences in resources, aim and recent
HP and fire observations, chosen after the primary test.

Alerts are the first per round passing threshold. Ties break on score
then slots. Volume thresholds use held round peaks retrospectively.
Lead from cutoff in seconds for correct named calls only. Flipped means
the correct helper but reversed direction. Wins are the predicted
killer's team winning on a correct call. Older and newer clocks differ
in eligibility and remaining time. Repeated rounds and events overlap,
and refits are overlapping checks. Intervals resample whole series with
fixed forecasts. Strict excludes both teams, event and map.

Screen geometry is a nominal FOV with wall, smoke and flash estimates.
A recent emitter near the other party is only a cue proxy. Neither
proves awareness, a coordinated trade, hearing or causal impact.
"""

import sys
from itertools import pairwise

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import OUT
from perception16 import frame
from quincecue16 import odds
from redbudcue16 import identity
from salalbank16 import geometry
from teakcue16 import stats
from zinniacue16 import events, read

LAGS = np.array([-32, -16, -1, 0, 8, 16, 24, 32, 48, 64])
N = 4


def cohort():
    z = read()
    events(z)
    now = z["shot"] + z["at"]
    victim = np.where(z["win"], z["j"], z["i"])
    rows = np.flatnonzero(z["yes"])
    ix = rows[np.argsort(-z["shot"][rows], kind="stable")]
    _, u = np.unique(np.c_[z["r"], now, z["who"], victim][ix], axis=0, return_index=True)
    k = ix[u]
    assert len(k) == 2412
    return dict(
        frame=z["frame"].iloc[k].reset_index(drop=True),
        r=z["r"][k],
        tick=now[k],
        shot=z["shot"][k],
        i=z["who"][k],
        j=victim[k],
        initial=z["pose"][k, 1],
        early=z["clock"][k],
        folds={key: (tr[:, k], te[:, k]) for key, (tr, te) in z["folds"].items()},
    )


def filename(part):
    return OUT / f"astercue-{part}-local.npz"


def extract(demo, key, group, death):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start, end = bounds[group["round"].to_numpy() - 1].T
    wanted = death[:, None] + LAGS
    usable = wanted <= end[:, None]
    parser = DemoParser(str(demo))
    roster = parser.parse_ticks(["team_num", *FIELDS], ticks=np.unique(np.r_[start, wanted[usable]]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert roster.index.is_unique
    slots = {}
    for tick in np.unique(start):
        a = roster.loc[tick]
        sides = [sorted(a.index[(a.health > 0) & (a.team_num == s)]) for s in (2, 3)]
        assert list(map(len, sides)) == [5, 5]
        slots[tick] = sides[0] + sides[1]
    ids = np.array([slots[t] for t in start], np.uint64)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(wanted.ravel(), 10), np.broadcast_to(ids[:, None], (*wanted.shape, 10)).ravel()]
    )
    x = roster.reindex(index)[FIELDS].fillna(0).to_numpy("f").reshape(len(ids), len(LAGS), 10, -1)
    x[~usable] = 0
    return dict(x=x, start=start, remaining=end - death)


def cache(z, begin, stop):
    d = z["frame"]
    groups = d.groupby(d.series.astype(str) + "/" + d.demo, sort=True).indices
    paths = {k: p for p, k in sources() if k in groups}
    assert len(groups) == len(paths)
    for part in range(begin, stop):
        if filename(part).exists():
            continue
        data = []
        for key, idx in list(groups.items())[part::N]:
            table = extract(paths[key], key.replace("/", "_"), d.iloc[idx], z["tick"][idx])
            data.append(dict(ix=idx, tick=z["tick"][idx], **table))
            print(part, len(data), len(idx), flush=True)
        np.savez(filename(part), **{k: np.concatenate([a[k] for a in data]) for k in data[0]}, lags=LAGS)


def restore(z):
    groups = []
    for k in range(N):
        with np.load(filename(k)) as f:
            np.testing.assert_array_equal(f["lags"], LAGS)
            groups.append({j: f[j] for j in ("ix", "x", "start", "tick", "remaining")})
    joined = {k: np.concatenate([a[k] for a in groups]) for k in groups[0]}
    order = joined["ix"].argsort()
    np.testing.assert_array_equal(joined["ix"][order], np.arange(len(order)))
    np.testing.assert_array_equal(joined["tick"][order], z["tick"])
    z.update({k: joined[k][order] for k in ("x", "start", "remaining")})
    np.testing.assert_allclose(z["shot"] - z["start"], z["early"] * 64)
    print("restored", len(order), flush=True)


S = np.arange(10)
AGES = (0, 16, 32)


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["r"])
    when = np.full(n, 129)
    helper = np.full(n, -1)
    trade = np.zeros(n, bool)
    indicators = np.zeros((n, len(AGES), 10, 10))
    for k, (r, death, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, amt = ev[lo:hi].T
        dt = tick - death
        opp = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        gun_kill = opp & (kind == 1) & (gun == 1)
        assert (gun_kill & (dt == 0) & (src == i) & (dst == j)).any()
        use = gun_kill & ((src == i) | (dst == i)) & (dt > 0) & (dt <= 128)
        when[k] = dt[use].min(initial=129)
        active = use & (dt == when[k])
        if active.sum() == 1:
            trade[k] = dst[active].item() == i
            helper[k] = src[active].item() if trade[k] else dst[active].item()
        for a, age in enumerate(AGES):
            past = (dt <= age) & (dt > age - 32)
            fire = past & (kind == 2) & (gun > 0) & (src >= 0)
            step = past & (kind == 3) & (src >= 0)
            hp = past & opp & (kind == 0) & (amt > 0) & (gun > 0)
            now = dt > 0
            indicators[k, a, src[fire], 0] = 1
            indicators[k, a, src[fire & now], 1] = 1
            np.add.at(indicators[k, a, :, 2], src[fire], 1)
            indicators[k, a, src[step], 3] = 1
            indicators[k, a, src[step & now], 4] = 1
            indicators[k, a, src[hp], 5] = 1
            indicators[k, a, dst[hp], 6] = 1
            indicators[k, a, src[hp & (dst == i)], 7] = 1
            indicators[k, a, dst[hp & (src == i)], 8] = 1
            np.add.at(indicators[k, a, :, 9], dst[hp], amt[hp] / 100)
    z.update(when=when, trade=trade, helper=helper, pulse=indicators)
    print("events", np.bincount(trade[helper >= 0]), "ties", ((when < 129) & (helper < 0)).sum(), flush=True)


def observe(z):
    known = z["x"][:, LAGS.searchsorted([-16, 0, 16, 32])].copy()
    init = np.zeros_like(known[:, 0])
    init[:, :, :6] = z["initial"][:, :, :6]
    init[:, :, 11] = z["initial"][:, :, 6]
    ticks = np.c_[z["shot"], z["tick"][:, None] + np.array([-16, 0, 16, 32])]
    poses = np.concatenate([init[:, None], known], 1)
    clock = (ticks - z["start"][:, None]) / 64
    geom = geometry(z["frame"], poses, np.arange(len(ticks)), clock)
    z.update(geom=geom, poses=poses)


def opportunity(z, age):
    n = len(z["r"])
    row = np.arange(n)
    killer = z["i"]
    victim = z["j"]
    a = AGES.index(age)
    k = a + 2
    allx = z["poses"]
    now = allx[:, k]
    before = allx[:, k - 1]
    live = now[:, :, 5] > 0
    opp = killer[:, None] // 5 != S // 5
    ok = live & opp
    active = (z["remaining"] > age) & live[row, killer] & ok.any(1) & (z["when"] > age)
    yes = active & (z["helper"] >= 0)
    assert ok[row[yes], z["helper"][yes]].all()
    assert not ok[row, victim].any()
    print(
        "at risk", age, active.sum(), "trade", (yes & z["trade"]).sum(), "repeat", (yes & ~z["trade"]).sum(), flush=True
    )
    signal = z["pulse"][:, a]
    context = np.c_[killer < 5, ok.sum(1), (live & ~opp).sum(1), z["early"], (z["tick"] - z["shot"]) / 64]
    victim_pos = z["x"][:, LAGS.searchsorted(-1)][row, victim, :3]

    def distance(pos):
        return np.exp(-np.linalg.norm(pos - victim_pos[:, None], axis=2) / 600)

    def channels(index, g=None):
        if g is None:
            g = z["geom"][:, index]
        x = allx[:, index]
        shot = g[row, :, killer]
        reverse = g[row, killer]
        hp = x[:, :, 5] / 100
        parts = [hp, distance(x[:, :, :3])]
        for dat in [shot, reverse]:
            parts.extend([dat[:, :, 0], dat[:, :, 3], dat[:, :, 4], dat[:, :, 6], dat[:, :, 5] * dat[:, :, 3]])
        return np.stack(parts, 2)

    def extension(index, g=None):
        if g is None:
            g = z["geom"][:, index]
        x = allx[:, index]
        foreign = (killer[:, None] != S) & ~opp
        risk = (g[:, :, :, 6] * foreign[:, :, None]).max(1)
        diversion = (g[:, :, :, 6] * foreign[:, None, :]).max(2)
        ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
        reverse = g[row, killer]
        direct = g[row, :, killer]
        return np.stack(
            [
                ready,
                x[:, :, 14] > 0,
                x[:, :, 9],
                np.minimum(x[:, :, 8], 30),
                x[:, :, 7] / 4500,
                direct[:, :, 1],
                direct[:, :, 2],
                direct[:, :, 3] * ready,
                reverse[:, :, 2],
                risk,
                diversion,
            ],
            2,
        )

    current = channels(k)
    support = extension(k)
    prior = channels(k - 1)
    change = current - prior
    delta = now[:, :, :3] - before[:, :, :3]
    rel = now[row, killer, None, :3] - now[:, :, :3]
    velocity = np.linalg.norm(delta, axis=2)
    gain = (delta * rel).sum(2) / np.linalg.norm(rel, axis=2).clip(min=1)
    motion = np.stack(
        [
            velocity,
            gain,
            change[:, :, 2],
            change[:, :, 3],
            change[:, :, 4],
            change[:, :, 5],
            change[:, :, 8],
            change[:, :, 9],
            change[:, :, 10],
        ],
        2,
    )
    # Ground proximity plus recent emissions. These are approximations
    # to opportunities, not hearing or timing of a reaction.
    gap = np.linalg.norm(rel, axis=2)
    sound = np.stack(
        [
            signal[:, :, 0] * (gap <= 2000),
            signal[:, :, 3] * (gap <= 1100),
            signal[row, killer, None, 0] * (gap <= 2000),
            signal[row, killer, None, 3] * (gap <= 1100),
        ],
        2,
    )
    peer = np.tile(S, (n, 1))
    for count in range(2, 5):
        r, j = np.where(ok & (ok.sum(1)[:, None] == count))
        peer[r, j] = np.roll(j.reshape(-1, count), 1, axis=1).ravel()
    idx = np.arange(n)[:, None], peer
    earlier = channels(0)
    kill = channels(2)
    laws = {}

    def add(name, x, emit=signal):
        actors = np.concatenate([x, emit], 2)
        pair = np.c_[context, actors[row, killer], (actors * ok[:, :, None]).max(1)]
        laws[name] = (pair, actors)

    if age == 16:
        hold = now.copy()
        hold[:, :, 3:5] = allx[:, 2, :, 3:5]

        def held_aim(pose, utility):
            g = z["geom"][:, k].copy()
            seen = frame(pose, pose[:, :, 10] > 0)[1] & (g[:, :, :, 1] > 0)
            if utility:
                seen &= (g[:, :, :, 2] == 0) & (pose[:, :, 14, None] <= 0)
            angle = degrees(pose)
            g[:, :, :, 3] = seen
            g[:, :, :, 4] = np.exp(-angle / 15)
            g[:, :, :, 5] = np.exp(-angle / 4)
            g[:, :, :, 6] = g[:, :, :, 4] * seen
            return np.concatenate([channels(k, g), extension(k, g)], 2)

        add("old_aim", held_aim(hold, True))
        add("unmasked", held_aim(now, False))
        add("old_line", np.concatenate([current[:, :, :2], kill[:, :, 2:], extension(k, z["geom"][:, 2])], 2))
    add("retained", earlier)
    add("kill", np.concatenate([kill, extension(2)], 2))
    add("pose", np.concatenate([current, support], 2))
    add("team", np.concatenate([current, support, motion, sound], 2))
    add("wrong", np.concatenate([current[idx], support[idx], motion[idx], sound[idx]], 2))
    add("silent", np.concatenate([current, support, motion], 2), signal[:, :, 5:])
    add(
        "no_step", np.concatenate([current, support, motion, sound[:, :, [0, 2]]], 2), np.delete(signal, [3, 4], axis=2)
    )

    def minus(v):
        return v - v[row, killer, None]

    role = np.stack(
        [
            minus(np.log1p(now[:, :, 5])),
            minus((now[:, :, 5] > 35).astype(float)),
            minus(np.minimum(now[:, :, 8], 10)),
            minus(support[:, :, 0]),
            minus(now[:, :, 7] / 4500),
            current[:, :, 3] - current[:, :, 8],
            current[:, :, 4] - current[:, :, 9],
            current[:, :, 5] - current[:, :, 10],
            current[:, :, 6] - current[:, :, 11],
            kill[:, :, 5] - kill[:, :, 10],
            minus(signal[:, :, 0]),
            minus(signal[:, :, 6]),
            signal[:, :, 7] - signal[:, :, 8],
            support[:, :, 9],
        ],
        2,
    )
    return dict(
        role=role,
        active=active,
        ok=ok,
        yes=yes,
        outcome=z["helper"],
        trade=z["trade"],
        age=age,
        models=laws,
        quiet=~(signal[:, :, 1] > 0).any(1),
        fresh=((current[:, :, 3] > 0) & (kill[:, :, 3] == 0) & ok).any(1),
        both=((current[:, :, 3] > 0) & (current[:, :, 8] > 0) & ok).any(1),
        no_line=~((current[:, :, 3] > 0) & ok).any(1),
    )


def fit(z, o, split):
    masks = z["folds"][split]
    use = o["active"]
    test = masks[1].any(0) & use
    event = o["yes"]
    trade = o["trade"]
    n = len(use)
    bank = {}
    comp = {}
    for name, (state, x) in o["models"].items():
        if name not in ("retained", "team", "kill", "pose") and (split != "strict" or o["age"] != 16):
            continue
        if o["age"] == 0 and name == "kill":
            continue
        if name == "pose" and o["age"] != 16:
            continue
        mass = np.zeros(n)
        slot = np.zeros((n, 10))
        favor = np.zeros_like(slot)
        for train, held in zip(*masks, strict=True):
            tr = train & use
            te = held & use
            if not te.any():
                continue
            mass[te] = odds(state, tr, te, event)
            slot[te] = identity(x, tr, te, o)
            # Conditional direction sees only the actual training helper
            # and all legally possible held helpers.
            a = np.flatnonzero(tr & event)
            b, w = np.where(te[:, None] & o["ok"])
            ix = np.r_[a, b]
            which = np.r_[o["outcome"][a], w]
            engage = np.c_[state[ix, :5], x[ix, z["i"][ix]], x[ix, which]]
            keep = np.arange(len(ix)) < len(a)
            y = np.r_[trade[a], np.zeros(len(b))]
            favor[b, w] = odds(engage, keep, ~keep, y, penalty=100)
        comp[name] = (mass, slot, favor)

    def pack(m, slot, d):
        return np.c_[m[:, None] * slot * d, m[:, None] * slot * (1 - d), 1 - m]

    for name, c in comp.items():
        bank[name] = pack(*c)
    if o["age"] == 16:
        m, s, d = comp["team"]
        h, j, k = comp["retained"]
        bank["old_clock"] = pack(h, s, d)
        bank["old_name"] = pack(m, j, d)
        bank["old_role"] = pack(m, s, k)
        duel = np.zeros_like(d)
        for train, held in zip(*masks, strict=True):
            a = np.flatnonzero(train & event)
            b, w = np.where((held & use)[:, None] & o["ok"])
            if len(b):
                ix = np.r_[a, b]
                which = np.r_[o["outcome"][a], w]
                x = o["role"][ix, which]
                keep = np.arange(len(ix)) < len(a)
                duel[b, w] = odds(x, keep, ~keep, np.r_[trade[a], np.zeros(len(b))], penalty=60)
        bank["duel"] = pack(m, s, duel)
    for v in bank.values():
        np.testing.assert_allclose(v.sum(1), 1)
        assert (v >= -1e-9).all()
    return test, bank


def compare(z, o, split, test, bank, rows):
    target = o["outcome"] + 10 * (~o["trade"])
    event = o["yes"]
    truth = np.eye(21)[np.where(event, target, 20)]
    idx = np.arange(len(event))
    actor = o["outcome"]

    def metrics(p):
        names = p[:, :10] + p[:, 10:20]
        same = truth[:, :10] + truth[:, 10:20]
        direction = p[idx, actor] / names[idx, actor].clip(min=1e-15)
        return {
            "named": ((truth - p) ** 2).sum(1),
            "nll": -(truth * np.log(p.clip(min=1e-15))).sum(1),
            "event": (truth[:, -1] - p[:, -1]) ** 2,
            "trade": ((truth[:, :10] - p[:, :10]).sum(1)) ** 2,
            "repeat": ((truth[:, 10:20] - p[:, 10:20]).sum(1)) ** 2,
            "helper": ((names - same) ** 2).sum(1) + (truth[:, -1] - p[:, -1]) ** 2,
            "given_role": (direction - o["trade"]) ** 2,
        }

    frame = z["frame"]
    model = bank["team"]
    new = metrics(model)
    for name, p in bank.items():
        if name == "team":
            continue
        base = metrics(p)
        for scope, mask in [
            ("all", test),
            ("quiet", o["quiet"]),
            ("opened", o["fresh"]),
            ("no_view", o["no_line"]),
            ("mutual", o["both"]),
            ("multiple", o["ok"].sum(1) > 1),
        ]:
            if scope != "all" and (split != "strict" or o["age"] != 16 or name not in ("retained", "pose", "kill")):
                continue
            for metric, j in new.items():
                if scope != "all" and metric != "named":
                    continue
                k = test & mask & (event if metric == "given_role" else True)
                if k.sum() < 2:
                    continue
                a, b = base[metric][k], j[k]
                rows.append(
                    dict(
                        task=metric,
                        scope=scope,
                        model="team",
                        ref=name,
                        age=o["age"],
                        split=split,
                        n=k.sum(),
                        events=event[k].sum(),
                        trades=(event[k] & o["trade"][k]).sum(),
                        base=a.mean(),
                        score=b.mean(),
                        gain=(a - b).mean(),
                        hits=((model[k, :20].argmax(1) == target[k]) & event[k]).sum(),
                        ref_hits=((p[k, :20].argmax(1) == target[k]) & event[k]).sum(),
                        **stats(frame.iloc[k], a - b),
                    )
                )
                if scope == "all" and metric == "named":
                    print(
                        "result",
                        o["age"],
                        split,
                        name,
                        k.sum(),
                        round(a.mean(), 6),
                        round(b.mean(), 6),
                        round(rows[-1]["series_low"], 6),
                        round(rows[-1]["series_high"], 6),
                        flush=True,
                    )


def calls(z, o, split, test, bank, rows):
    age = o["age"]
    tick = z["tick"] + age
    keys = ("team", "retained", "kill", "duel") if age and split == "strict" else ("team",)
    for model in keys:
        if model not in bank:
            continue
        p = bank[model]
        for tag in ("trade", "repeat", "best"):
            if tag != "best" and (split != "strict" or age != 16):
                continue
            if tag == "trade":
                actor = p[:, :10].argmax(1)
                role = np.ones(len(tick), bool)
            elif tag == "repeat":
                actor = p[:, 10:20].argmax(1)
                role = np.zeros(len(tick), bool)
            else:
                u = p[:, :20].argmax(1)
                actor = u % 10
                role = u < 10
            predicted = np.where(role, actor, z["i"])
            win = (z["frame"].win.to_numpy() > 0) == (predicted < 5)
            score = p[np.arange(len(p)), actor + 10 * (~role)]
            yes = o["yes"]
            correct = yes & (o["outcome"] == actor) & (role == o["trade"])

            def report(
                scope,
                level,
                actor=actor,
                role=role,
                win=win,
                score=score,
                yes=yes,
                correct=correct,
                model=model,
                tag=tag,
            ):
                q = np.flatnonzero(test & (score >= level))
                if not q.size:
                    return
                order = q[np.lexsort((z["j"][q], z["i"][q], -score[q], tick[q], z["r"][q]))]
                k = order[np.unique(z["r"][order], return_index=True)[1]]
                good = k[correct[k]]
                lead = z["when"][good] - age
                best = (o["outcome"][k] == actor[k]) & yes[k]
                reverse = (o["trade"][k] != role[k]) & best
                rows.append(
                    dict(
                        task="alert",
                        scope=scope,
                        age=age,
                        split=split,
                        model=model,
                        call=tag,
                        threshold=level,
                        n=len(k),
                        events=yes[k].sum(),
                        trades=o["trade"][good].sum(),
                        hits=len(good),
                        rate=correct[k].mean(),
                        forecast=score[k].mean(),
                        flipped=reverse.sum(),
                        wrong=(yes[k] & ~best).sum(),
                        none=(~yes[k]).sum(),
                        lead=np.median(lead) / 64 if len(good) else np.nan,
                        second=(lead >= 64).sum(),
                        half=(lead >= 32).sum(),
                        wins=win[good].sum(),
                    )
                )
                if split == "strict" and age == 16 and model == "team" and scope == "volume100":
                    high = k[np.argsort(-score[k])]
                    for q in np.r_[
                        high[correct[high]][:1],
                        high[(z["when"][high] >= age + 64) & correct[high]][:1],
                        high[(o["outcome"][high] == actor[high]) & (role[high] != o["trade"][high])][:1],
                        high[~yes[high]][:1],
                    ]:
                        print(
                            "sample",
                            tag,
                            z["r"][q],
                            z["tick"][q],
                            z["i"][q],
                            z["j"][q],
                            actor[q],
                            role[q],
                            round(score[q], 5),
                            o["outcome"][q],
                            o["trade"][q],
                            z["when"][q],
                            win[q],
                            flush=True,
                        )

            for level in (
                [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7] if split == "strict" and age == 16 else [0.2, 0.4]
            ):
                report("first", level)
            if split == "strict":
                q = np.flatnonzero(test)
                peak = np.zeros(z["r"].max() + 1)
                np.maximum.at(peak, z["r"][q], score[q])
                for size in (100, 250):
                    report("volume" + str(size), np.sort(peak)[-size])
                if age == 16:
                    for a, b in pairwise([0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]):
                        k = test & (score >= a) & (score < b)
                        if k.any():
                            rows.append(
                                dict(
                                    task="calibration",
                                    scope="all",
                                    age=age,
                                    split=split,
                                    model=model,
                                    call=tag,
                                    threshold=a,
                                    n=k.sum(),
                                    hits=correct[k].sum(),
                                    rate=correct[k].mean(),
                                    forecast=score[k].mean(),
                                )
                            )


def evaluate(z):
    labels(z)
    observe(z)
    rows = []
    for age in (16, 0, 32):
        o = opportunity(z, age)
        for split in z["folds"] if age == 16 else ("strict",):
            test, p = fit(z, o, split)
            compare(z, o, split, test, p, rows)
            calls(z, o, split, test, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "astercue.csv", index=False, float_format="%.11f")


def main():
    z = cohort()
    if len(sys.argv) > 1:
        cache(z, *map(int, sys.argv[1:]))
        return
    restore(z)
    evaluate(z)


if __name__ == "__main__":
    main()
