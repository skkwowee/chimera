"""When one attacker wounds a player, who finishes the fight?

Use the two-team support cohort at injury, requiring the injured player
V to be alive through that tick. The attacker A and V both have living
teammates. No future participation requirement. Another live attacker J
is selected prospectively. Repeat means A kills V with a gun in ticks
1..128. Relay means another attacker does so. First requires another
attacker's hit before A hits V again. No evidence of coordination is
required. Late means a relay death in 32..128, treating earlier deaths
as failures. A trade is a firearm kill on the second attacker by a
teammate of V, strictly after the relay and within 128 further ticks.
Reversal requires V to kill A with a gun within 128 ticks and survive
that tick. Return requires reversal then relay by tick 128 after injury.
Return_named further requires J to kill V. Leading means the second
kill has at least 32 ticks of lead, not necessarily the first. Hold
all time limits fixed from injury. Count short rounds as observed.

The interest is predicting another attacker's intervention. Pair includes
the focal players, inventory, geometry and teammate activity, but omits
teammate aim and sight to V. Current adds their readiness, aim, potential
sight, motion and crossfire. Static uses instantaneous coverage alone.
Reverse flips only projected rays. Wrong rotates teammate headings among
living allies of A excluding A. Lag substitutes earlier sight and position
for coverage but keeps current readiness. First restricts to the first
eligible injury per round before scoring. Alarms are the first crossing.
Old shots and steps are messages by V in ticks -63..-32. The cue variant
relates these to changes in aim and movement through impact. Placebo
replaces the emitted messages with those of a living ally. Recent uses
ticks -31..0. Distance weights use the factual V's position throughout.

Split models estimate which death belongs to a different attacker using
training fatalities only, then multiply by frozen held 2s victim risk.
Sequence uses separately predicted reversal and conditional return.
Given_death and given_reversal are retrospective calibration diagnostics.
The shooter-side round test fits branch values conditional on observed
training fates. Held predictions integrate over branches at frozen actor
risk and forecast finisher probabilities. Weak uses pair, relay current
and extra cue. Reversal and response win scores instead fit the result
conditional on a reversal, with or without a split for a trade. Compare
on held rows using the predicted sequence, never the event labels.
Previous means the previous ten-player count benchmark.

Projected motion, sight, footsteps and shooting are replay estimates,
never a claim that players saw, heard or intended anything. Overlapping
injuries can describe the same fight. Strict training folds exclude both
teams, tournament and map. Scores weight series then rounds then rows.
Bootstrap intervals resample series with fitted probabilities fixed.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from estuaryvalue16 import standard
from gapfresh16 import rotate
from havenbomb16 import logistic
from history16 import OUT, development
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from reefhelp16 import flash
from scipy.special import expit


def data():
    full = read()
    use = full["live"][np.arange(len(full["r"])), full["j"]]

    def access(name, cols):
        with np.load(OUT / (name + "-local.npz")) as f:
            for k in ("r", "tick"):
                np.testing.assert_array_equal(full[k], f[k])
            return [f[k][use] for k in cols]

    z = {k: arr[use] for k, arr in full.items()}
    z["loaded"], z["wait"] = access("estuarygun", ["loaded", "wait"])
    with np.load(OUT / "estuarybank-local.npz") as f:
        np.testing.assert_array_equal(f["r"], full["r"])
        np.testing.assert_array_equal(f["tick"], full["tick"])
        bank = [f["strict_" + k][:, use] for k in ["train", "test", "offset"]]
    actor, holder = access("grovenet-strict-holder", ["actor224", "win224"])
    risk = actor[:, :, 1, 0].astype(float) * z["live"]
    previous = access("grovebomb-win", ["count"])[0]
    assert np.all(bank[1].sum(0) == 1)
    return z, bank, risk, dict(previous=previous, holder=holder)


def design(z):
    a, v = z["i"], z["j"]
    u = np.arange(len(a))
    x = z["x"][:, -1]
    old = z["x"][:, 1]
    cur = x[:, :, :3]
    prior = old[:, :, :3]
    ally = z["guard"]
    slots = np.arange(10)
    other = z["live"] & z["ours"] & (slots != v[:, None])
    loaded = z["loaded"]
    wait = z["wait"]
    ready = loaded * np.exp(-wait / 12)
    fire = z["emit"][:, 1, :, 0] > 0
    oldfire = z["emit"][:, 0, :, 0] > 0
    steps = z["emit"][:, 1, :, 1] > 0
    oldstep = z["emit"][:, 0, :, 1] > 0
    active = z["damage"][:, 1].sum(1) > 0
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    cur_ray = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    old_ray = z["wall"][:, 0] & ~z["screen"][:, 0]
    aim = np.exp(-degrees(x) / 15)
    lag = np.exp(-degrees(old) / 15)

    def norm(y):
        return np.linalg.norm(y, axis=-1)

    def unit(y):
        return y / norm(y)[..., None].clip(min=1)

    dr = cur - cur[u, v, None]
    distance = norm(dr)
    near = np.exp(-distance / 900)
    old_dist = norm(prior - prior[u, v, None])
    close = np.exp(-norm(cur - cur[u, a, None]) / 900)
    angle = (unit(dr) * unit(dr[u, a, None])).sum(2)
    move = ((old_dist - distance) / 240).clip(-1, 1)
    projected = z["line"][:, :2].mean(1)
    reverse = z["line"][:, 2:].mean(1)

    def peak(y, mask=ally):
        return (y * mask).max(1)

    busy = (~loaded[u, a]) | (wait[u, a] >= 12)
    base = [
        z["dmg"] / 100,
        z["j"] < 5,
        ally.sum(1),
        other.sum(1),
        near[u, a],
        distance[u, a] / 1800,
        (z["tick"] - z["start"]) / 64,
        move[u, a],
        busy,
        peak(close),
        peak(near),
        peak(near, other),
        peak(near * ready),
        peak(near * fire),
        peak(near * steps),
        peak(close * near),
        peak(close, other),
        peak(near * oldfire),
        peak(near * active),
        peak(near * gear),
        peak(near * hp),
        peak(near * (1 - angle)),
    ]
    for i, j in ((a, v), (v, a)):
        base.extend(
            [
                hp[u, i],
                gear[u, i],
                x[u, i, 8].clip(0, 30),
                loaded[u, i],
                wait[u, i].clip(0, 48),
                ready[u, i],
                fire[u, i],
                oldfire[u, i],
                active[u, i],
                steps[u, i],
                oldstep[u, i],
                aim[u, i, j],
                cur_ray[u, i, j],
                lag[u, i, j],
                old_ray[u, i, j],
                projected[u, i, j],
                z["screen"][u, 1, i, j],
                flash(z)[u, i],
                (z["damage"][u, 1, i, j] > 0),
            ]
        )
    peer = rotate(ally)
    swap = x.copy()
    swap[:, :, 3:5] = x[u[:, None], peer, 3:5]
    wrong = np.exp(-degrees(swap) / 15)
    xbase = np.column_stack(base)
    features = {"pair": xbase}

    def assign(heading, reach, visible, range_weight):
        focus = heading[u, :, v]
        out = visible[u, :, v]
        ahead = reach[u, :, v]
        spot = np.maximum(out, 0.7 * ahead)
        score = (0.05 + 0.95 * focus) * (0.1 + 0.90 * range_weight) * (0.1 + 0.9 * spot) * (0.2 + 0.8 * ready)
        h = (score * ally).argmax(1)
        frozen = [
            peak(out),
            peak(out * focus),
            peak(range_weight * focus),
            peak(range_weight * out),
            peak(out * focus * ready),
            peak(out * focus * fire),
            peak(out * focus * (1 - angle)),
            peak(focus * ready),
            peak(out * focus * busy[:, None]),
            peak(out * heading[u, v]),
            (out * ally).sum(1),
        ]
        dynamic = [
            peak(ahead),
            peak(ahead * focus),
            peak(ahead * focus * ready),
            peak(ahead * range_weight),
            peak(score),
            peak(score * (1 - angle)),
            peak(ahead * focus * fire),
            peak(ahead * focus * (~fire)),
            peak(score * busy[:, None]),
            peak(score * heading[u, v]),
            peak(score * move),
        ]
        for val in (gear, hp, loaded, ready, steps, fire, active, angle, close, range_weight, move, out, focus, ahead):
            dynamic.append(val[u, h])
        return np.column_stack(frozen), np.column_stack(dynamic), h

    pick = {"closest": (ally * near).argmax(1)}
    for key, orient, line, ray, dist in [
        ("current", aim, projected, cur_ray, near),
        ("wrong", wrong, projected, cur_ray, near),
        ("reverse", aim, reverse, cur_ray, near),
        ("lag", lag, old_ray, old_ray, np.exp(-old_dist / 900)),
    ]:
        static, added, h = assign(orient, line, ray, dist)
        if key == "current":
            features["static"] = np.c_[xbase, static]
            pick["instant"] = assign(aim, cur_ray, cur_ray, near)[2]
        features[key] = np.c_[xbase, static, added]
        pick[key] = h
    j = pick["current"]
    pick["rotate"] = peer[u, j]
    assert ally[u, j].all()
    gap = aim[u, :, v] - lag[u, :, v]
    turn = gap.clip(min=0)
    focus = aim[u, :, v] * np.maximum(cur_ray[u, :, v], 0.7 * projected[u, :, v])

    def cue(src, when):
        sound = z["emit"][u, when, src]
        gun = (sound[:, 0, None] > 0) * np.exp(-old_dist / 1200)
        foot = (sound[:, 1, None] > 0) * np.exp(-old_dist / 440)
        result = [peak(turn * near), peak(focus * turn), peak(focus * move), peak(focus * steps), peak(focus * oldfire)]
        for intensity in (gun, foot):
            result.extend(
                [
                    peak(intensity),
                    peak(turn * intensity),
                    peak(turn * focus * intensity),
                    peak(steps * focus * intensity),
                    peak(fire * focus * intensity),
                ]
            )
        return np.column_stack(result)

    alt = rotate(z["live"])[u, v]
    for key, who, when in [("cue", v, 0), ("placebo", alt, 0), ("recent", v, 1)]:
        features[key] = np.c_[features["current"], cue(who, when)]
    masks = dict(
        busy=busy,
        quiet=~fire[u, j] & ~oldfire[u, j],
        cross=(angle[u, j] <= 0.5) & cur_ray[u, j, v] & cur_ray[u, a, v],
        ready=ready[u, j] > 0.5,
        blocked=~cur_ray[u, j, v],
        earlier=(z["emit"][u, 0, v] > 0).any(1),
        multiple=ally.sum(1) > 1,
        open=~cur_ray[u, j, v] & (projected[u, j, v] > 0),
    )
    return features, pick, masks


def labels(z, pick):
    a = z["i"]
    v = z["j"]
    u = np.arange(len(a))
    t = z["died"][u, v]
    killer = z["killer"][u, v]
    loss = t <= 128
    relay = loss & (killer >= 0) & (killer != a)
    repeat = loss & (killer == a)
    assert z["guard"][u[relay], killer[relay]].all()
    later = z["died"][u, killer]
    reply = z["killer"][u, killer]
    trade = relay & (reply >= 0) & (later > t) & (later <= t + 128)
    taken = z["died"][u, a]
    named = relay & (killer == pick["current"])
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    time = np.full((len(a), 10), 999)
    ret = np.full(len(a), 999)
    for k, (r, tick) in enumerate(zip(z["r"], z["tick"], strict=True)):
        low, high = np.searchsorted(events[:, 0], [r, r + 1])
        _, clock, i, j, gun, kind, damage = events[low:high].T
        lag = clock - tick
        valid = (
            (lag > 0)
            & (lag <= 128)
            & (i >= 0)
            & (j >= 0)
            & (i // 5 != j // 5)
            & (gun == 1)
            & (kind == 0)
            & (damage > 0)
        )
        targets = valid & (j == v[k])
        np.minimum.at(time[k], i[targets], lag[targets])
        ret[k] = lag[valid & (i == v[k])].min(initial=999)
    original = time[u, a].copy()
    time[u, a] = 999
    secondary = time.min(1)
    first_hit = secondary < original
    counter = ret < secondary
    reversal = (taken < t) & (taken <= 128) & (z["killer"][u, a] == v)
    handoff = reversal & relay
    outcomes = dict(
        reversal=reversal,
        return_hit=handoff,
        return_named=handoff & named,
        relay=relay,
        named=named,
        late=relay & (t >= 32),
        first=first_hit,
        repeat=repeat,
        trade=trade,
        unanswered=relay & ~counter,
        death=loss,
    )
    stats = dict(
        shooter_lag=taken, killer=killer, t=t, ret=ret, other=secondary, again=original, preempt=(taken < t) & relay
    )
    assert np.all(later[relay] > t[relay])
    return outcomes, stats


def forecasts(d, z, bank, X, y):
    Y = np.column_stack(list(y.values())).astype(float)
    pred = {k: np.full(Y.shape, np.nan) for k in X}
    frame = d.iloc[z["r"]]
    teams = frame.pair.str.split("|", regex=False)
    for n, (a, b) in enumerate(zip(*bank[:2], strict=True)):
        if not b.any():
            continue
        assert set(teams[a].explode()).isdisjoint(teams[b].explode())
        for field in ("event", "map"):
            assert set(frame[field][a]).isdisjoint(frame[field][b])
        for k, x in X.items():
            pred[k][b] = logistic(x[a], Y[a], x[b])
        if n % 20 == 0:
            print("fold", n, flush=True)
    assert all(np.isfinite(p).all() for p in pred.values())
    return {k: dict(zip(y, v.T, strict=True)) for k, v in pred.items()}


def evaluate(d, z, bank, X, y, risk, prior, p):
    # Factor the chance of a relay through the held risk of the victim's death.
    # Fit the conditional head only among training fatalities. Price the same
    # states for shooter-side round wins, fixing the held death probability.
    victim = z["j"]
    sign = np.where(z["i"] < 5, 1.0, -1.0)
    outcome = (d.win.to_numpy()[z["r"]] == (sign > 0)).astype(float)
    u = np.arange(len(victim))
    death = risk[u, victim]
    split = {key: np.zeros_like(death) for key in ("pair", "current", "cue")}
    second = {key: np.zeros((len(victim), 2)) for key in ("pair", "current", "wrong", "reverse")}
    values = {key: np.where(sign > 0, val, 1 - val) for key, val in prior.items()}
    for name in ("direct", "loss", "relay", "weak", "extra", "reversal", "response", "swap"):
        values[name] = np.zeros_like(death)
    for train, test, offset in zip(*bank, strict=True):
        if not test.any():
            continue
        cond = train & y["death"]
        for key in split:
            x = X[key]
            split[key][test] = logistic(x[cond], y["relay"][cond, None].astype(float), x[test]).ravel()
        exposed = train & y["reversal"]
        target = np.column_stack([y["return_hit"], y["return_named"]]).astype(float)
        for key in second:
            x = X[key]
            second[key][test] = logistic(x[exposed], target[exposed], x[test])
        margin = offset * sign
        state = intercept(np.c_[margin, 0.2 * standard(X["cue"], train)])
        loss = 2 * y["death"].astype(float)
        role = 2 * y["relay"].astype(float)
        # Separate value of reversal from whether it is traded back.
        rev = y["reversal"].astype(float)
        ret = y["return_hit"].astype(float)
        for trade in (False, True):
            design = np.c_[state, 2 * rev, 2 * ret] if trade else np.c_[state, 2 * rev]
            beta = fit(design[train], outcome[train], 155, margin[train])
            logits = margin[test] + state[test] @ beta[: state.shape[1]]
            base = expit(logits)
            changed = expit(logits + 2 * beta[state.shape[1]])
            probability = p["current"]["reversal"][test]
            estimate = base + probability * (changed - base)
            if trade:
                refund = expit(logits + 2 * beta[-2:].sum())
                for key, feature in [("response", "current"), ("swap", "wrong")]:
                    values[key][test] = estimate + probability * second[feature][test, 0] * (refund - changed)
            else:
                values["reversal"][test] = estimate
        for name, cols in (("direct", []), ("loss", [loss]), ("relay", [loss, role])):
            design = np.column_stack([state, *cols])
            beta = fit(design[train], outcome[train], 155, margin[train])
            logit = margin[test] + state[test] @ beta[: state.shape[1]]
            live = expit(logit)
            if not cols:
                values[name][test] = live
                continue
            dead = expit(logit + 2 * beta[state.shape[1]])
            expected = live + death[test] * (dead - live)
            if name == "loss":
                values[name][test] = expected
            else:
                diff = expit(logit + 2 * beta[-2:].sum()) - dead
                for k, f in (("relay", "current"), ("weak", "pair"), ("extra", "cue")):
                    values[k][test] = expected + death[test] * split[f][test] * diff
    for key, cond in split.items():
        p["split_" + key] = dict(relay=cond * death)
        p["conditional_" + key] = dict(relay=cond)
    for key, mech in second.items():
        p["given_" + key] = dict(return_hit=mech[:, 0], return_named=mech[:, 1])
        p["sequence_" + key] = {k: v * p["current"]["reversal"] for k, v in p["given_" + key].items()}
    p["holder"] = dict(death=death)
    return values, outcome


def summarize(d, z, groups, pick, y, stats, p, values, outcome):
    rows = []
    r = z["r"]
    tick = z["tick"]
    groups = dict(all=r >= 0, **groups)
    mask = np.zeros(len(r), bool)
    mask[first(r >= 0, r, tick)] = True
    groups["first"] = mask
    for name, sub in groups.items():
        ix = np.flatnonzero(sub)
        fr = d.iloc[r[ix]]
        wt = weights(fr)
        rows.append(
            dict(
                section="audit",
                scope=name,
                n=len(ix),
                rounds=len(np.unique(r[ix])),
                **{k: v[ix].sum() for k, v in y.items()},
                preempt=stats["preempt"][ix].sum(),
            )
        )

        def score(task, ref, key, target, left, right, ix=ix, fr=fr, wt=wt, name=name):
            label = target[ix]
            old = (left[ix] - label) ** 2
            new = (right[ix] - label) ** 2
            ci = compare(fr, old - new, wt)
            rows.append(
                dict(
                    section="score",
                    scope=name,
                    n=len(ix),
                    task=task,
                    ref=ref,
                    key=key,
                    base=wt @ old,
                    brier=wt @ new,
                    gain=wt @ (old - new),
                    low=ci["series_low"],
                    high=ci["series_high"],
                    forecast=wt @ right[ix],
                    rate=wt @ label,
                    shift=wt @ np.abs(right[ix] - left[ix]),
                )
            )

        for task in y:
            if name not in ("all", "first") and task not in ("relay", "return_hit"):
                continue
            tests = [
                ("pair", "current"),
                ("wrong", "current"),
                ("lag", "current"),
                ("reverse", "current"),
                ("static", "current"),
                ("current", "cue"),
                ("placebo", "cue"),
                ("recent", "cue"),
            ]
            if task == "relay":
                tests.extend(
                    [("current", "split_current"), ("split_pair", "split_current"), ("split_current", "split_cue")]
                )
            if task in ("return_hit", "return_named"):
                tests.extend(
                    [
                        ("current", "sequence_current"),
                        ("sequence_pair", "sequence_current"),
                        ("sequence_wrong", "sequence_current"),
                        ("sequence_reverse", "sequence_current"),
                    ]
                )
            if task == "death":
                tests.append(("holder", "current"))
            if name not in ("all", "first", "earlier", "quiet"):
                tests = tests[:2]
            for old, new in tests:
                score(task, old, new, y[task], p[old][task], p[new][task])
        for key, h in pick.items():
            if key == "current":
                continue
            if name not in ("all", "first", "quiet", "multiple"):
                continue
            old = y["relay"] & (h == stats["killer"])
            new = y["named"]
            gain = new[ix].astype(float) - old[ix]
            ci = compare(fr, gain, wt)
            rows.append(
                dict(
                    section="identity",
                    scope=name,
                    n=len(ix),
                    ref=key,
                    key="current",
                    baseline_hits=old[ix].sum(),
                    correct=new[ix].sum(),
                    available=y["relay"][ix].sum(),
                    gain=wt @ gain,
                    low=ci["series_low"],
                    high=ci["series_high"],
                )
            )
        if name in ("all", "first", "quiet", "busy", "earlier"):
            ids = ix[y["death"][ix]]
            fr2 = d.iloc[r[ids]]
            for old, new in [("pair", "current"), ("current", "cue")]:
                a = "conditional_" + old
                b = "conditional_" + new
                score("given_death", a, b, y["relay"], p[a]["relay"], p[b]["relay"], ids, fr2, weights(fr2))
            rev_ix = ix[y["reversal"][ix]]
            rev_f = d.iloc[r[rev_ix]]
            if rev_f.series.nunique() >= 10:
                for old in ("pair", "wrong", "reverse"):
                    score(
                        "given_reversal",
                        "given_" + old,
                        "given_current",
                        y["return_hit"],
                        p["given_" + old]["return_hit"],
                        p["given_current"]["return_hit"],
                        rev_ix,
                        rev_f,
                        weights(rev_f),
                    )
            for old, new in [
                ("previous", "relay"),
                ("holder", "relay"),
                ("direct", "loss"),
                ("loss", "relay"),
                ("weak", "relay"),
                ("relay", "extra"),
                ("direct", "reversal"),
                ("reversal", "response"),
                ("previous", "response"),
                ("swap", "response"),
            ]:
                score("win", old, new, outcome, values[old], values[new])
    for task in ("relay", "named", "late", "return_hit", "return_named"):
        for key in ("pair", "current", "wrong", "cue", "split_current", "sequence_current"):
            if task not in p[key]:
                continue
            for level in (0.08, 0.15, 0.25) if task.startswith("return") else (0.15, 0.25, 0.4):
                val = p[key][task]
                ix = first(val >= level, r, tick)
                if not len(ix):
                    continue
                hit = y[task][ix]
                lag = stats["t"][ix][hit]
                rows.append(
                    dict(
                        section="alarm",
                        scope="all",
                        task=task,
                        key=key,
                        threshold=level,
                        n=len(ix),
                        correct=hit.sum(),
                        miss=(~hit).sum(),
                        rate=hit.mean(),
                        forecast=val[ix].mean(),
                        median=np.median(lag) / 64 if hit.any() else np.nan,
                        shooter_half=(stats["shooter_lag"][ix][hit] >= 32).sum()
                        if task.startswith("return")
                        else np.nan,
                        half=(lag >= 32).sum(),
                        one=(lag >= 64).sum(),
                        traded=y["trade"][ix][hit].sum(),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "jettycover.csv", index=False, float_format="%.9f")
    print(
        tab[(tab.scope == "all") & tab.task.isin(["relay", "win", "given_death"]) & (tab.section == "score")][
            ["task", "ref", "key", "base", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z, bank, risk, prior = data()
    X, pick, groups = design(z)
    y, stats = labels(z, pick)
    print({key: v.sum() for key, v in y.items()}, flush=True)
    p = forecasts(d, z, bank, X, y)
    values, outcome = evaluate(d, z, bank, X, y, risk, prior, p)
    summarize(d, z, groups, pick, y, stats, p, values, outcome)
    np.savez_compressed(
        OUT / "jettycover-local.npz",
        r=z["r"],
        tick=z["tick"],
        start=z["start"],
        i=z["i"],
        j=z["j"],
        chosen=pick["current"],
        sequence=p["sequence_current"]["return_hit"],
        sequence_named=p["sequence_current"]["return_named"],
        **stats,
        **{"y_" + k: v for k, v in y.items()},
        **{"p_" + k: v for k, v in p["current"].items()},
        **{"win_" + k: v for k, v in values.items()},
    )


if __name__ == "__main__":
    main()
