"""Nephrite. Before opening damage, forecast one rival facing two friends.

Spectator only. Predict at every regular development preplant 5v5 pause
without any prior opposing gun damage. No future casualty, shot, injury,
survival, trading opportunity or visibility requirement enters eligibility.
Select the first distinct opposing firearm HP pair 1 to 5 seconds away.
Any gun HP earlier than one second, ties, absent first hit, or any death
before impact count as no event. A gunshot before impact is allowed.
Strict silence sensitivity additionally counts <1s gunfire as a miss.

For each side the rival is their opponent in the first pair. A second
friend can hurt that rival (help), or the rival can damage a different
friend (exposure). Score the earlier direction at +1 to +64 ticks from
impact, neither for no action or ties. No intention or actual trade
kill implied. Keep immediately fatal opening hits.
Forecast all possible rivals at each pause, never supply the actual
participant. Fit a shared team gate and a five-way rival conditional
logit. Train a conflict gate and conditional direction on opening roles
in training only. Sum predicted joint masses over all rival candidates.
Development exclusively. Folds exclude held event and both teams, plus
map in strict. Cluster intervals resample series at fixed forecasts.

Primary comparison: Full vs Static in three-way Brier, with all pauses.
Single takes the strongest individual features against each possible
rival. Static adds second-strongest aim, range, probable sight, possible
lateral openings, sound proxies, spacing-weighted shared pressure and
teammate alignment. Group omits the four additional cue features.
Space omits both those and the lateral lines. Shift rotates the entire added block to the next
rival. All models share the same opening and rival selection gates,
including those controls. Rate replaces the conditional direction with
its pooled training frequency. History includes 0.5 and 1s changes in
aim, range and estimated sight. Wrong_time cycles earlier friends only.
Full adds projected openings at current velocities. Reverse negates
the projection. Wrong reassigns projected lines within the same roster.
These map probes ignore future utilities. The current sight estimate
includes map, smoke, flash and approximate field of view. Step and shot
flags are replay estimates from Edgeboard, not observed perceptions.
No causal reading or player-perspective information claim.

Wait suffix splits the opening probability into probability of reaching
one second without firearm damage or death and then probability of a
qualifying opening given that interval. Teams_quiet additionally counts
gunshots before +64 as failures in training and evaluation. All these
are secondary comparisons. Given scores the actual rival branch only
among qualifying openings. Direction additionally conditions on a
second distinct friend giving or receiving damage. Named scores all
ten rival and direction possibilities with a residual outcome. No_prior
requires no shot at ages 0 through 64 across all ten at the pause.

First rows select the earliest threshold hit per round and side, separately
for each model. Named requires both a second encounter and correct rival identity.
Reported early, no_opening and unanswered respectively count HP
before one second, no HP in five seconds and qualifying HP without the
second encounter. They do not exhaust misses. Clean, won, help and alive
count correct calls with no early gunfire, side victory, friendly damage
first, and help while original participant lives. Lead to first shot or HP,
HP time and second encounter time are medians on correct calls in seconds.
Gain is observed minus predicted frequency for calls, otherwise reduction
in summed Brier including the residual class. Samples overlap. Printed
slots start at 1, zero means absent, times are relative ticks at 64 Hz.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from competition16 import degrees
from exactbridge16 import partners
from groveview16 import clock
from history16 import OUT, development
from ilmeniteview16 import choose, errors
from rotateroute16 import bootstrap
from scipy.special import softmax
from varisciteview16 import logistic


def clocks(d, h):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    assert (np.diff(raw[:, 0]) >= 0).all()
    with np.load(OUT / "edgeboard-local.npz") as bank:
        idx = np.flatnonzero(bank["valid"].all(1))
        r = bank["r"][idx]
    assert (h[r, -1, :, 5] > 0).all() and not h[r, -1, :, 13].any()
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    start = np.full(seq.max() + 1, len(d))
    np.minimum.at(start, seq, np.arange(len(d)))
    tick = clock(d)[r]
    n = len(r)
    keep = np.ones(n, bool)
    pair = np.full((n, 2), -1)
    hp, shot, death, last = np.full((4, n), 999)
    times = np.full((n, 2, 2), 999)
    actor_end = np.full((n, 2), 999)
    member = np.full((n, 2, 2), -1)
    for k, beg in enumerate(start[seq[r]]):
        a, b = np.searchsorted(raw[:, 0], [beg, beg + 1])
        _, time, i, j, gun, kind, amt = raw[a:b].T
        dt = time - tick[k]
        hurt = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1) & (kind == 0) & (amt > 0)
        if (hurt & (dt <= 0)).any():
            keep[k] = False
            continue
        fired = (gun == 1) & (kind == 2) & (i >= 0)
        last[k] = (-dt[fired & (dt <= 0)]).min(initial=999)
        shot[k] = dt[fired & (dt > 0)].min(initial=999)
        death[k] = dt[(kind == 1) & (dt > 0)].min(initial=999)
        hp[k] = dt[hurt].min(initial=999)
        if not 64 <= hp[k] <= 320 or death[k] < hp[k]:
            continue
        top = np.unique(raw[a:b][hurt & (dt == hp[k]), 2:4], axis=0)
        if len(top) != 1:
            continue
        pair[k] = np.sort(top[0])
        for side in range(2):
            actor, opp = pair[k, side], pair[k, 1 - side]
            actor_end[k, side] = dt[(kind == 1) & (j == actor) & (dt >= hp[k])].min(initial=999)
            after = hurt & (dt > hp[k]) & (dt <= hp[k] + 64)
            for q, mask in enumerate([after & (j == opp) & (i != actor), after & (i == opp) & (j != actor)]):
                if mask.any():
                    t = dt[mask].min()
                    times[k, side, q] = t
                    member[k, side, q] = (i if q == 0 else j)[mask & (dt == t)].min()
    z = dict(
        r=r,
        seq=seq[r],
        tick=tick,
        pair=pair,
        idx=idx,
        hp=hp,
        shot=shot,
        death=death,
        last=last,
        times=times,
        end=actor_end,
        member=member,
    )
    z = {k: v[keep] for k, v in z.items()}
    z["rival"] = z["pair"][:, ::-1]
    z["help"] = z["times"][:, :, 0] < z["times"][:, :, 1]
    z["danger"] = z["times"][:, :, 0] > z["times"][:, :, 1]
    z["race"] = z["help"] | z["danger"]
    z["clean"] = z["shot"] >= 64
    z["hit"] = z["pair"][:, 0] >= 0
    print(
        "cohort",
        len(z["r"]),
        len(np.unique(z["seq"])),
        z["hit"].sum(),
        "roles",
        z["help"].sum(),
        z["danger"].sum(),
        "clean",
        z["race"][z["clean"]].sum(),
        flush=True,
    )
    return z


def design(d, h, z):
    ix = z["idx"]
    r = z["r"]
    n = len(ix)
    # Index [pause, team, rival, friend], never a realized injury pairing.
    foe = np.arange(10).reshape(2, 5)[::-1, :, None]
    team = np.arange(10).reshape(2, 5)[:, None, :]
    edge = 5 * team + foe % 5
    opp = 5 * foe + team % 5
    with np.load(OUT / "edgeboard-local.npz") as s:
        st = s["state"][ix][:, edge]
        cue = s["cue"][ix][:, edge]
        proj = s["forward"][ix]
        rev = s["reverse"][ix]
        side = s["side"][ix][:, edge]
    with np.load(OUT / "pastview-local.npz") as f:
        past = f["possible"][r, -3:]

    # Historical flags include map, FOV, smoke and estimated flash.
    def rank(x):
        return np.sort(x, axis=3)[:, :, :, ::-1]

    def best(x):
        return x.max(3)

    def second(x):
        return rank(x)[:, :, :, 1]

    near, a, b = st[..., 0], st[..., 2], st[..., 3]
    sight, threat = st[..., 9], st[..., 10]
    wall = st[..., 13]
    np.testing.assert_array_equal(sight, past[:, -1, team, foe])

    def stack(*items):
        return np.stack(items, 3).reshape(n * 2, 5, -1).astype(float)

    role = stack(
        best(near),
        best(a),
        best(b),
        best(a * b),
        best(a * near),
        best(b * near),
        best(sight),
        best(threat),
        best(a * sight),
        best(b * threat),
        best(wall),
        best(st[..., 17]),
        best(st[..., 19]),
        best(st[..., 21]),
        best(st[..., 23]),
        best(cue[..., 1]),
        best(cue[..., 3]),
        best(cue[..., 4]),
        best(cue[..., 5]),
        best(cue[..., 8]),
        best(cue[..., 9]),
    )
    # Pair movement controls: nearest other friend for every possible friend.
    p = h[r, -1, :, :3].reshape(n, 2, 5, 3)
    dist = np.linalg.norm(p[:, :, :, None] - p[:, :, None], axis=4)
    close = np.exp(-dist / 600) * (~np.eye(5, dtype=bool))

    def shared(q):
        return (close[:, :, None] * q[:, :, :, None] * q[:, :, :, :, None]).max((3, 4))

    def context(q):
        return (q * close.max(3)[:, :, None]).max(3)

    def availability(a, b, near, seen, alert, wall):
        pressure = near * (0.2 + 0.4 * a + 0.4 * b) + 0.5 * (seen + alert)
        return stack(
            second(near),
            second(a),
            second(b),
            second(a * b),
            second(wall),
            second(seen),
            second(alert),
            second(pressure),
            shared(pressure),
            context(pressure),
            shared(near),
            context(near),
            best(a * seen),
            best(b * alert),
            second(a * seen),
            second(b * alert),
        )

    avail = availability(a, b, near, sight, threat, wall)
    timing = []
    for t in (-3, -2):
        angles = np.exp(-degrees(h[r, t]) / 20)
        aim = angles[:, team, foe]
        faced = angles[:, foe, team]
        old = h[r, t, :, :3]
        adj = np.exp(-np.linalg.norm(old[:, team] - old[:, foe], axis=-1) / 900)
        seen = past[:, t, team, foe].astype(float)
        alert = past[:, t, foe, team].astype(float)
        timing.append((aim, faced, adj, seen, alert))

    def evolution(wrong=False):
        old, older = timing[1], timing[0]
        if wrong:
            old, older = [tuple(np.roll(v, 1, axis=3) for v in chosen) for chosen in (old, older)]
        current = [a, b, near, sight, threat]
        cols = []
        for x, y, w in zip(current, old, older, strict=True):
            change = x - w
            cols.extend([best(change), best(-change), second(change), best((x - y) * (y - w))])
        return stack(*cols)

    def future(f, wrong=False):
        toward = f[:, edge, 0].astype(float)
        rev = f[:, opp, 0].astype(float)
        if wrong:
            toward, rev = [np.roll(v, 1, axis=3) for v in (toward, rev)]
        opening = np.maximum(toward, rev)
        new = toward * (1 - sight)
        exposed = rev * (1 - threat)
        return stack(
            best(toward),
            best(rev),
            second(toward),
            second(rev),
            second(new),
            second(exposed),
            best(toward * a),
            best(rev * b),
            second(toward * a),
            second(rev * b),
            shared(opening),
            context(opening),
            best(new * a),
            best(exposed * b),
            best(toward * near),
            second(toward * near),
        )

    common = stack(
        best(side[..., 0]),
        second(side[..., 0]),
        best(side[..., 1]),
        second(side[..., 1]),
        second(cue[..., 8]),
        second(cue[..., 9]),
        best(cue[..., 10]),
        best(cue[..., 11]),
    )
    sec = d.seconds.to_numpy()[r] / 100
    info = np.c_[np.ones(n * 2), np.tile([0, 1], n), sec.repeat(2), np.exp(-z["last"] / 64).repeat(2)]
    teamx = np.c_[info, role.mean(1), role.max(1)]
    gate = np.c_[teamx, avail.mean(1), avail.max(1)]

    def concat(*v):
        return np.concatenate([np.broadcast_to(info[:, None], (n * 2, 5, 4)), role, *v], 2)

    # The main control already includes the two strongest current
    # lines, orientation, proximity, recent fire, steps and spacing.
    history = evolution()
    x = dict(
        single=concat(),
        static=concat(avail, common),
        space=concat(avail),
        group=concat(avail, common[:, :, :4]),
        shift=concat(np.roll(avail, 1, axis=1), np.roll(common, 1, axis=1)),
        history=concat(avail, common, history),
        wrong_time=concat(avail, common, evolution(True)),
        full=concat(avail, common, history, future(proj)),
        reverse=concat(avail, common, history, future(rev)),
        wrong=concat(avail, common, history, future(proj, True)),
    )
    return gate, x


def learn(d, z, gate, x, clean=False):
    r = z["r"]
    n = len(r) * 2
    idx = np.arange(n)
    candidates = np.arange(5)
    rival = z["rival"].ravel()
    event = rival >= 0
    if clean:
        event &= z["clean"].repeat(2)
    assignment = rival[:, None] % 5 == candidates
    safe = ((z["hp"] >= 64) & (z["death"] >= 64)).repeat(2)
    if clean:
        safe &= z["clean"].repeat(2)
    assert (safe[event]).all()
    race = z["race"].ravel() & event
    help_first = z["help"].ravel() & event
    obs = {k: m[idx, rival % 5] for k, m in x.items()}
    for split in ("teams", "strict") if not clean else ("teams",):
        out = {k: np.zeros((n, 5, 2)) for k in x}
        gate_pred = np.zeros(n)
        later = np.zeros(n)
        prior = np.zeros(n)
        roles = np.zeros((n, 5))
        hold = np.zeros(n, int)
        actual = {k: np.zeros((n, 5, 2)) for k in x}
        for tr, te in partners(d, r, 0, "both", split == "strict"):
            test = te.repeat(2)
            train = tr.repeat(2)
            hold[test] += 1
            fit = event & train
            danger = race & train
            gate_pred[test] = logistic(gate, train, event, test)
            maintain = logistic(gate, train, safe, test)
            later[test] = maintain * logistic(gate, train & safe, event, test)
            prior[test] = help_first[danger].mean()
            stat = x["static"]
            shared = choose(stat[fit], assignment[fit], l2=18)
            roles[test] = softmax(stat[test] @ shared, axis=1)
            for name, matrix in x.items():
                # Train only on the relevant outcomes. Forecast every
                # possible role without a realized test assignment.
                def predict(group, label, source=obs[name], matrix=matrix, test=test):
                    data = np.concatenate([source[group], matrix[test].reshape(-1, matrix.shape[-1])])
                    fit = np.arange(len(data)) < group.sum()
                    target = np.zeros(len(data))
                    target[fit] = label[group]
                    return logistic(data, fit, target, ~fit).reshape(-1, 5)

                p = predict(fit, race)
                q = predict(danger, help_first)
                actual[name][test] = np.stack([p * q, p * (1 - q)], 2)
                out[name][test] = actual[name][test] * roles[test, :, None] * gate_pred[test, None, None]
        assert (hold == 1).all() and np.isfinite(out["full"]).all()
        print("fit", split, clean, "event", event.sum(), "race", race.sum(), "help", help_first.sum(), flush=True)
        actual["rate"] = actual["static"].sum(2, keepdims=True) * np.stack([prior, 1 - prior], 1)[:, None]
        out["rate"] = actual["rate"] * roles[:, :, None] * gate_pred[:, None, None]
        for method in ("full", "static", "single", "shift", "rate", "space", "group"):
            out[method + "_wait"] = actual[method] * roles[:, :, None] * later[:, None, None]
        yield split, out, actual, roles, gate_pred


def evaluate(d, z, results, clean, rows):
    split, out, actual, roles, mass = results
    split = split + "_quiet" if clean else split
    n = len(mass)
    k = np.arange(n)
    r = z["r"].repeat(2)
    rival = z["rival"].ravel()
    event = rival >= 0
    if clean:
        event &= z["clean"].repeat(2)
    race = z["race"].ravel() & event
    truth = np.stack([z["help"].ravel(), z["danger"].ravel()], 1) & event[:, None]
    role = (rival[:, None] % 5 == np.arange(5)) & event[:, None]
    names = (role[:, :, None] & truth[:, None]).reshape(n, -1)
    pairs = [
        ("static", "single"),
        ("static", "shift"),
        ("static", "rate"),
        ("history", "static"),
        ("history", "wrong_time"),
        ("full", "static"),
        ("full", "history"),
        ("full", "reverse"),
        ("full", "wrong"),
    ]

    def add(task, mask, pred, label):
        ci = bootstrap(d, r[mask])
        score = {key: errors(p, label)[mask] for key, p in pred.items()}
        cc = list(pairs)
        if "static_wait" in pred:
            cc += [
                ("full_wait", "full"),
                ("full_wait", "static_wait"),
                ("static_wait", "single_wait"),
                ("static_wait", "shift_wait"),
                ("static_wait", "rate_wait"),
                ("static_wait", "group_wait"),
                ("static_wait", "space_wait"),
            ]
        for model, ref in cc:
            rows.append(
                dict(
                    task=task,
                    split=split,
                    model=model,
                    ref=ref,
                    n=mask.sum(),
                    events=label[mask].sum(),
                    loss=score[model].mean(),
                    **ci(score[ref] - score[model]),
                )
            )

    side = {key: v.sum(1) for key, v in out.items()}
    add("race", r >= 0, side, truth)
    add("named", r >= 0, {key: v.reshape(n, -1) for key, v in out.items()}, names)
    add("no_prior", z["last"].repeat(2) > 64, side, truth)
    cond = {key: v[k, rival % 5] for key, v in actual.items()}
    add("given", event, cond, truth)
    add("direction", race, {key: v / v.sum(1, keepdims=True) for key, v in cond.items()}, truth)
    seq = z["seq"].repeat(2) * 2 + k % 2
    tick = z["tick"].repeat(2)
    assist = z["times"].reshape(-1, 2).min(1)
    end = z["end"].ravel()
    lag = z["hp"].repeat(2)
    fire = z["shot"].repeat(2)
    for variant in ("static", "full", "full_wait", "static_wait", "single_wait"):
        for test, p, observed, cuts in [
            ("any", side[variant].sum(1), race, (0, 0.05, 0.10, 0.20, 0.30)),
            ("help", side[variant][:, 0], truth[:, 0], (0.025, 0.05, 0.10, 0.20)),
            ("danger", side[variant][:, 1], truth[:, 1], (0.025, 0.05, 0.10, 0.20)),
            (
                "named",
                out[variant].sum(2).max(1),
                role[k, out[variant].sum(2).argmax(1)] & race,
                (0.025, 0.05, 0.10, 0.20),
            ),
        ]:
            for cut in cuts:
                if variant == "single_wait" and test != "any":
                    continue
                ix = first(seq, tick, p, p >= cut)
                if len(ix) < 20:
                    continue
                good = ix[observed[ix]]

                def med(values, good=good):
                    return np.median(values[good]) / 64 if len(good) else np.nan

                rows.append(
                    dict(
                        task="first_" + test,
                        split=split,
                        model=variant,
                        cut=cut,
                        n=len(ix),
                        hits=len(good),
                        early=(lag[ix] < 64).sum(),
                        no_opening=(lag[ix] > 320).sum(),
                        unanswered=(event[ix] & ~race[ix]).sum(),
                        misses=len(ix) - len(good),
                        estimate=p[ix].mean(),
                        precision=observed[ix].mean(),
                        clean=(fire[good] >= 64).sum(),
                        hp=med(lag),
                        race_time=med(assist),
                        lead=med(np.minimum(fire, lag)),
                        won=z["won"].ravel()[good].sum(),
                        help=truth[good, 0].sum(),
                        alive=(truth[good, 0] & (assist[good] < end[good])).sum(),
                        **bootstrap(d, r[ix])((observed - p)[ix]),
                    )
                )
    if split == "teams":
        p = side["static_wait"].sum(1)
        selected = first(seq, tick, p, p >= 0.1)
        for key, mask in dict(
            aid=truth[:, 0] & (assist < end) & (fire >= 64),
            exposed=truth[:, 1] & (fire >= 64),
            early=lag < 64,
            false=~race & (lag >= 64),
        ).items():
            ids = selected[mask[selected]]
            if not len(ids):
                continue
            ix = ids[p[ids].argmax()]
            h, s = divmod(ix, 2)
            meta = d.iloc[r[ix]]
            print(
                key,
                meta["map"],
                meta["round"],
                "tick",
                tick[ix],
                "side",
                s,
                "p",
                round(p[ix], 3),
                "predicted rival",
                out["static_wait"][ix].sum(1).argmax() + 1 + (1 - s) * 5,
                "pair T CT",
                z["pair"][h] + 1,
                "member",
                z["member"][h, s] + 1,
                "shot,hp,race",
                fire[ix],
                lag[ix],
                assist[ix],
                flush=True,
            )


def main():
    d, h, *_ = development()
    z = clocks(d, h)
    gate, x = design(d, h, z)
    z["won"] = np.stack([d.win.to_numpy()[z["r"]] == 1, d.win.to_numpy()[z["r"]] == 0], 1)
    rows = []
    for clean in (False, True):
        for result in learn(d, z, gate, x, clean):
            evaluate(d, z, result, clean, rows)
    pd.DataFrame(rows).to_csv(OUT / "nephriteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
