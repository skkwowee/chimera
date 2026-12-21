"""Absolute replay events within freeze-to-round-end bounds, development only.

First opposing firearm damage in ticks 1 through 128 is measured twice.
The global endpoint is the side. Opposite sides at one tick count as a tie.
The focused endpoint is the first throwing-team player to damage any
opponent with a new zero-to-positive flash report. Multiple first edges
share a no-unique-response label. Short rounds remain in the denominator.
Pops with overlapping response windows can share outcomes. A second
evaluation takes just the first qualifying detonation per round.
Reported flash duration need not equal actual impairment or a countdown.
Gun and step messages do not establish that any player heard them.
A zero step count means no message recorded. The sound scope excludes
demos missing the channel. First calls per round use the maximum of the
five attack probabilities at the first qualifying clock. Half and second
count correct names with at least 32 and 64 ticks of lead, respectively.

events columns: r tick i j gun kind damage. kind 0 hurt, 1 death,
2 weapon_fire, 3 player_sound step. j=-1 for emissions. Unknown=-1.
"""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, development

ROOT = OUT / "popfire_local"
FILE = OUT / "popfire-local.npz"


def extract(path, key, rows):
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    events = dict(demo.parse_events(["player_death", "player_hurt", "weapon_fire", "player_sound"]))
    roster = demo.parse_ticks(["team_num", "health"], ticks=np.unique(bounds[:, 0]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    blocks = []
    for number, frame in rows.groupby("round"):
        r = frame.index.min()
        start, end = bounds[number - 1]
        freeze = roster.loc[start]
        ids = [sorted(freeze.index[(freeze.team_num == t) & (freeze.health > 0)]) for t in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        players = pd.Index(list(map(str, ids[0] + ids[1])))
        for code, name in enumerate(("player_hurt", "player_death", "weapon_fire", "player_sound")):
            if code == 3 and name not in events:
                continue
            table = events[name]
            use = table[(table.tick >= start) & (table.tick <= end)]
            if code == 3:
                use = use[use.step == 1]
            if use.empty:
                continue
            uid = players.get_indexer(use.user_steamid.astype(str))
            attack = players.get_indexer(use.attacker_steamid.astype(str)) if code < 2 else uid
            victim = uid if code < 2 else np.full(len(uid), -1)
            gun = use.weapon.str.removeprefix("weapon_").isin(GUNS).to_numpy() if code != 3 else np.zeros(len(uid))
            dmg = use.dmg_health.to_numpy(int) if code == 0 else np.zeros(len(uid))
            blocks.append(
                np.column_stack(
                    [np.full(len(uid), r), use.tick.to_numpy(int), attack, victim, gun, np.full(len(uid), code), dmg]
                )
            )
    val = np.vstack(blocks).astype(int)
    return val[np.lexsort((val[:, 1], val[:, 0]))]


def events(d):
    ROOT.mkdir(exist_ok=True)
    group = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    done = set()
    bank = []
    for path, name in sources():
        if name not in group or name in done:
            continue
        key = name.replace("/", "_")
        f = ROOT / (key + ".npz")
        if not f.exists():
            value = extract(path, key, d.iloc[group[name]])
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, events=value)
            tmp.replace(f)
        with np.load(f) as z:
            bank.append(z["events"])
        done.add(name)
        if len(done) % 5 == 0:
            print(len(done), flush=True)
    assert done == set(group)
    data = np.vstack(bank)
    data = data[np.lexsort((data[:, 1], data[:, 0]))]
    np.savez_compressed(FILE, events=data, done=sorted(done))
    print(len(done), data.shape, np.bincount(data[:, 5]), flush=True)
    return data


def first(matrix):
    lag = matrix.min((1, 2))
    match = (matrix == lag[:, None, None]) & (lag[:, None, None] < 129)
    ix = match.sum((1, 2)) == 1
    choice = match.reshape(len(match), 100).argmax(1)
    i, j = np.where(ix, choice // 10, -1), np.where(ix, choice % 10, -1)
    side = match.any(2).reshape(-1, 2, 5).any(2)
    cls = np.where(side.sum(1) == 1, 1 + side.argmax(1), 0)
    return cls, lag, i, j


def labels(z, log):
    """Separate future damage labels and strictly past cues.
    Same-side simultaneous hits have a side label, but no single edge.
    Repeat packets on one directed edge at a tick count once.
    """
    r, tick, who = (z[k] for k in ("r", "tick", "who"))
    np.testing.assert_array_equal(z["offsets"][:5], [-64, -32, -16, -1, 0])
    assert (z["x"][:, 3:5, :, 5] > 0).all()
    new = (z["x"][:, 3, :, 14] == 0) & (z["x"][:, 4, :, 14] > 0)
    opposition = who[:, None] // 5 != np.arange(10) // 5
    n = len(r)
    when = np.full((n, 10, 10), 129, np.int16)
    death = when.copy()
    prior = np.zeros((n, 10, 3), np.int16)
    emit = np.full((n, 10, 2), 129, np.int16)
    assert np.all(np.diff(log[:, 0]) >= 0)
    for key, ix in pd.Series(r).groupby(r).indices.items():
        u, v = np.searchsorted(log[:, 0], [key, key + 1])
        assert v > u
        _, t, a, b, gun, kind, damage = log[u:v].T
        opp = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1)
        hit = opp & (kind == 0) & (damage > 0)
        kill = opp & (kind == 1)
        shot = (a >= 0) & (kind == 2) & (gun == 1)
        step = (a >= 0) & (kind == 3)
        for k in ix:
            lag = t - tick[k]
            after = (lag > 0) & (lag <= 128)
            before = (lag >= -64) & (lag < 0)
            for channel, signal in enumerate((shot, step)):
                np.add.at(prior[k, :, channel], a[signal & before], 1)
                q = after & signal
                np.minimum.at(emit[k, :, channel], a[q], lag[q])
            np.add.at(prior[k, :, 2], b[hit & before], 1)
            for matrix, signal in ((when, hit), (death, kill)):
                q = after & signal
                np.minimum.at(matrix[k], (a[q], b[q]), lag[q])
    cls, delay, i, j = first(when)
    # Every qualifying edge is opposing, so an enemy recipient implies
    # an attacker from the throwing team.
    relevant = np.where((new & opposition)[:, None, :], when, 129)
    _, reply, helper, target = first(relevant)
    assert (reply >= delay).all()
    assert (helper[helper >= 0] // 5 == who[helper >= 0] // 5).all()
    return dict(
        r=r,
        tick=tick,
        who=who,
        cls=cls,
        delay=delay,
        i=i,
        j=j,
        when=when,
        death=death,
        new=new,
        reply=reply,
        helper=helper,
        target=target,
        prior=prior,
        emit=emit,
    )


def check(d, log, keys=None):
    """Compare independent older one-second emission windows, firing,
    and overlapping postplant firearm damage and deaths."""
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].sum(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0].sum(1)
    times = np.empty(len(d), int)
    valid = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        name = f"{series}_{demo}"
        if keys is not None and name not in keys:
            continue
        bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
        times[ix] = bounds[d["round"].to_numpy()[ix] - 1, 0] + d.seconds.to_numpy()[ix] * 64
        valid.extend(ix)
    valid = np.asarray(valid)
    counts = np.zeros((2, len(d), 10), int)
    for _, ix in d.iloc[valid].groupby(["series", "demo", "round"]).indices.items():
        idx = np.asarray(valid)[ix]
        key = idx.min()
        a, b = np.searchsorted(log[:, 0], [key, key + 1])
        _, t, i, _, gun, kind, _ = log[a:b].T
        for code, flag in enumerate(((kind == 2) & (gun == 1), kind == 3)):
            tt, ii = t[flag], i[flag]
            if code == 1:
                tt, ii = np.unique(np.c_[tt, ii], axis=0).T
            lag = times[idx, None] - tt
            row, col = np.where((lag >= 0) & (lag < 64))
            assert (ii[col] >= 0).all()
            np.add.at(counts[code], (idx[row], ii[col]), 1)
    for x, y in zip(counts, (shot, step), strict=True):
        np.testing.assert_array_equal(x[valid], y[valid])
    if keys is None:
        with np.load(OUT / "fuseclock-local.npz") as data:
            plant = np.full(len(d), 10**9, int)
            plant[data["r"]] = data["tick"]
        r, t, i, j, gun, kind, damage = log.T
        use = (t > plant[r]) & ((kind == 1) | ((kind == 0) & (damage > 0)))
        current = np.c_[r, t - plant[r], i, j, gun, kind][use]
        earlier = np.load(OUT / "fusecover-events-local.npz")["events"]
        np.testing.assert_array_equal(current[np.lexsort(current.T)], earlier[np.lexsort(earlier.T)])
    return counts


def design(z, targets, field):
    """At least one opposing flash_duration onset at t.

    Only recipient flags and geometry (wall/smoke) use the end of t.
    Player orientation, position, motion and discharge history end at
    t-1 or earlier. Public clock and grenade location are spectator data.
    """
    from competition16 import degrees

    who = z["who"]
    new = targets["new"]
    opp = who[:, None] // 5 != np.arange(10) // 5
    sel = np.flatnonzero((opp & new).any(1))
    ally = who[sel, None] // 5 * 5 + np.arange(5)
    enemy = (1 - who[sel, None] // 5) * 5 + np.arange(5)
    idx = np.arange(len(sel))[:, None]
    x = z["x"][sel, :4].copy()
    now = x[:, 3]
    assert (now[..., 5] > 0).all()
    # No future carry. A missing historical pose contributes zero motion.
    missing = x[..., 5] <= 0
    x[missing] = np.broadcast_to(now[:, None], x.shape)[missing]
    v = now[..., :3] - x[:, 1, :, :3]
    early = x[:, 1, :, :3] - x[:, 0, :, :3]
    fresh = new[sel][idx, enemy]
    duration = z["x"][sel, 4, :, 14][idx, enemy] * fresh
    hit = targets["new"][sel][idx, ally]
    home = now[idx, ally]
    away = now[idx, enemy]
    vec = away[:, None, :, :3] - home[:, :, None, :3]
    dist = np.linalg.norm(vec, axis=3)
    place = np.exp(-dist / 800)
    grenade = np.linalg.norm(home[..., :3] - z["xyz"][sel, None], axis=2)

    def pair(arr):
        return arr[idx[:, :, None], ally[:, :, None], enemy[:, None, :]]

    wall = pair(field["wall"][sel])
    clear = wall & ~pair(field["smoke"][sel])
    theta = degrees(now)
    incoming = np.exp(-pair(theta.transpose(0, 2, 1)) / 16)
    role = ally == who[sel, None]
    armed = (home[..., 8] > 0) & (home[..., 9] == 0)
    shifted = (ally + 1) % 5 + ally // 5 * 5
    swap = now.copy()
    swap[idx, ally, 3:5] = now[idx, shifted, 3:5]
    old = now.copy()
    old[..., 3:5] = x[:, 1, :, 3:5]
    status = targets["prior"][sel]

    def stack(*values):
        return np.stack(np.broadcast_arrays(*values), axis=2).astype(float)

    def add(*values):
        return np.concatenate(values, axis=2)

    base = stack(
        role,
        ally >= 5,
        z["clock"][sel, None],
        home[..., 5],
        home[..., 7],
        armed,
        hit,
        np.exp(-grenade / 900),
        fresh.sum(1, keepdims=True),
        duration.max(1, keepdims=True),
    )

    def arc(values, angle=theta):
        selected = values[:, None, :]

        def peak(u):
            return (u * selected).max(2)

        aim = np.exp(-pair(angle) / 12)
        location = add(base, stack(peak(place), peak(place * armed[:, :, None])))
        facing = add(location, stack(peak(aim), peak(incoming), peak(aim * place)))
        scene = add(facing, stack(peak(clear), peak(clear * aim), peak(clear * incoming)))
        return location, facing, scene

    def approach(values, motion):
        actor = motion[idx, ally]
        closing = (actor[:, :, None] * vec).sum(3) / dist.clip(1)
        mask = values[:, None, :]
        return stack(
            np.linalg.norm(actor, axis=2).clip(max=140),
            np.where(mask, closing, -np.inf).max(2).clip(-140, 140),
            (np.maximum(closing, 0) * place * mask).max(2).clip(0, 140),
        )

    location, facing, scene = arc(fresh)
    steps = approach(fresh, v)
    other = v.copy()
    other[idx, ally] = v[idx, shifted]
    wrong = np.roll(fresh, 1, axis=1)
    cues = np.log1p(status[idx, ally])
    move = add(scene, steps)
    forms = dict(
        distance=location,
        aim=facing,
        scene=scene,
        motion=move,
        full=add(move, cues),
        rotate=add(arc(fresh, degrees(swap))[2], steps, cues),
        lag=add(arc(fresh, degrees(old))[2], steps, cues),
        other=add(scene, approach(fresh, other), cues),
        earlier=add(scene, approach(fresh, early), cues),
        wrong=add(arc(wrong)[2], approach(wrong, v), cues),
        shifted=add(move, np.log1p(status[idx, shifted])),
        no_step=add(move, cues[:, :, [0, 2]]),
        no_gun=add(move, cues[:, :, [1, 2]]),
    )
    # Compare only those other than the thrower for a direct teammate
    # ranking; the full five-way risk set always includes the thrower.
    score = pair(theta)

    def top(u):
        return np.where(role, np.inf, u).argmin(1)

    best = top(np.where(fresh[:, None], score, np.inf).min(2))
    nearest = top(np.where(fresh[:, None], dist, np.inf).min(2))
    advance = top(-steps[..., 1])
    masks = dict(
        quiet=~status[:, :, :1].any((1, 2)),
        long=duration.max(1) >= 1,
        open_line=(clear & fresh[:, None]).any((1, 2)),
        preaim=((score <= 12) & fresh[:, None] & ~role[:, :, None]).any((1, 2)),
    )
    return sel, forms, masks, dict(aim=best, nearest=nearest, approach=advance)


def forecast(d, n, z, targets, field):
    from fusehunt16 import fit
    from fuserisk16 import sets
    from gapdouble16 import setup

    sel, forms, masks, heuristic = design(z, targets, field)
    r = z["r"][sel]
    tick = z["tick"][sel]
    g = np.repeat(np.arange(len(sel)), 5)
    actual = targets["helper"][sel]
    y = np.where(actual >= 0, actual % 5, 5)
    truth = np.eye(6)[y]
    label = truth[:, :5].reshape(-1, 1)
    delay = targets["reply"][sel]
    same = actual == z["who"][sel]
    other = (actual >= 0) & ~same
    coverage = np.load(OUT / "demosound-local.npz")["available"][r]
    assert not targets["prior"][sel[~coverage], :, 1].any()
    beginning = np.zeros(len(r), bool)
    order = np.lexsort((tick, r))
    beginning[order[np.unique(r[order], return_index=True)[1]]] = True
    out = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        prob = {k: np.full((len(sel), 6), np.nan) for k in forms}
        for a, b in sets(d, n, r, split):
            for key, v in forms.items():
                x = v.reshape(len(g), -1)
                p = fit(x, label, g, a, b).reshape(-1, 5)
                prob[key][b] = np.c_[p, 1 - p.sum(1)]
        assert all(np.isfinite(v[use]).all() for v in prob.values())
        np.savez_compressed(
            OUT / f"popfire-{split}-local.npz",
            sel=sel[use],
            r=r[use],
            tick=tick[use],
            actor=actual[use],
            reply=delay[use],
            **{k: v[use] for k, v in prob.items()},
        )
        for scope, subset in dict(
            all=use,
            first=beginning,
            sound=coverage,
            quiet=masks["quiet"],
            long=masks["long"],
            blocked=~masks["open_line"],
            aimed=masks["preaim"],
        ).items():
            ix = use & subset
            if ix.sum() < 5:
                continue
            diff = setup(d, r[ix])
            loss = {}
            fixed = {}
            for key, v in prob.items():
                loss[key] = ((v[ix] - truth[ix]) ** 2).sum(1)
                t = v[ix].copy()
                t[:, :5] *= ((1 - prob["distance"][ix, 5]) / t[:, :5].sum(1))[:, None]
                t[:, 5] = prob["distance"][ix, 5]
                fixed[key] = ((t - truth[ix]) ** 2).sum(1)
            for key, v in prob.items():
                if scope != "all" and key not in ("full", "distance", "scene", "motion"):
                    continue
                enemy = targets["target"][sel]
                labels = np.c_[r, tick + delay, actual, enemy]
                row = dict(
                    split=split,
                    scope=scope,
                    model=key,
                    n=ix.sum(),
                    rounds=len(set(r[ix])),
                    contacts=((actual >= 0) & ix).sum(),
                    thrower=(same & ix).sum(),
                    ally=(other & ix).sum(),
                    unique_hits=len(np.unique(labels[ix & (actual >= 0)], axis=0)),
                    ambiguous=(ix & (delay <= 128) & (actual < 0)).sum(),
                    early=(ix & (delay < 32)).sum(),
                    after_second=(ix & (delay >= 64) & (actual >= 0)).sum(),
                    forecast=(1 - v[ix, 5]).sum(),
                    brier=loss[key].mean(),
                    fixed=fixed[key].mean(),
                    correct=(v[ix, :5].argmax(1) == y[ix]).sum(),
                    **{f"{k}_correct": ((p == y) & other & ix).sum() for k, p in heuristic.items()},
                )
                for ctrl in ("distance", "scene", "motion"):
                    row.update({f"{ctrl}_{k}": value for k, value in diff(loss[ctrl] - loss[key]).items()})
                if key == "full":
                    gain = loss["distance"] - loss[key]
                    elapsed = delay[ix]
                    row.update(
                        early_gain=np.mean(gain * (elapsed < 32)),
                        late_gain=np.mean(gain * ((elapsed >= 32) & (elapsed <= 128))),
                        none_gain=np.mean(gain * (elapsed > 128)),
                    )
                    for ctrl in ("rotate", "lag", "wrong", "other", "earlier", "shifted", "no_step", "no_gun"):
                        row.update({f"{ctrl}_{k}": value for k, value in diff(loss[ctrl] - loss[key]).items()})
                    row.update({f"role_{k}": value for k, value in diff(fixed["distance"] - fixed[key]).items()})
                if key in ("distance", "scene", "full") and scope in ("all", "quiet"):
                    for pct in (10, 25, 40):
                        candidate = np.flatnonzero(ix & (v[:, :5].max(1) >= pct / 100))
                        candidate = candidate[np.lexsort((tick[candidate], r[candidate]))]
                        choice = candidate[np.unique(r[candidate], return_index=True)[1]]
                        correct = v[choice, :5].argmax(1) == y[choice]
                        prefix = f"call{pct}_"
                        row[prefix + "n"] = len(choice)
                        row[prefix + "expected"] = v[choice, :5].max(1).sum()
                        row[prefix + "correct"] = correct.sum()
                        row[prefix + "half"] = (correct & (delay[choice] >= 32)).sum()
                        row[prefix + "second"] = (correct & (delay[choice] >= 64)).sum()
                out.append(row)
    return pd.DataFrame(out)


def summary(d, n, z, l):
    who = z["who"]
    threat = np.arange(10) // 5 != who[:, None] // 5
    attacked = l["new"] & threat
    fresh = attacked.any(1)
    q = l["reply"] <= 128
    hit = l["helper"] >= 0
    known = l["i"] >= 0
    response_same = l["helper"] == who
    score = l["cls"]
    first_throw = (score > 0) & (score == 1 + who // 5)
    hit_duration = z["x"][np.arange(len(who)), 4, l["target"], 14]
    out = []
    for split, mask in (("core", z["r"] < n), ("extra", z["r"] >= n)):
        for scope, a in dict(
            all=mask,
            exposed=fresh,
            unexposed=~fresh,
            long_report=(np.where(attacked, z["x"][:, 4, :, 14], 0).max(1) >= 1),
            no_firing=fresh & ~l["prior"][:, :, 0].any(1),
        ).items():
            use = a & mask
            out.append(
                dict(
                    split=split,
                    scope=scope,
                    model="audit",
                    n=use.sum(),
                    rounds=len(set(z["r"][use])),
                    enemy=fresh[use].sum(),
                    recipients=attacked[use].sum(),
                    t=(score[use] == 1).sum(),
                    ct=(score[use] == 2).sum(),
                    no_hit=(l["delay"][use] == 129).sum(),
                    tied=((score[use] == 0) & (l["delay"][use] <= 128)).sum(),
                    side_first=(first_throw & use).sum(),
                    other_first=((score > 0) & ~first_throw & use).sum(),
                    contact_first=(known & q & (l["reply"] == l["delay"]) & use).sum(),
                    contacts=(hit & use).sum(),
                    thrower=(response_same & use).sum(),
                    ally=(hit & ~response_same & use).sum(),
                    early=(use & (l["reply"] < 32)).sum(),
                    after_second=(use & hit & (l["reply"] >= 64)).sum(),
                    ambiguous=(use & q & ~hit).sum(),
                    within_duration=(use & hit & (l["reply"] <= 64 * hit_duration)).sum(),
                )
            )
    return pd.DataFrame(out)


def main():
    from history16 import load_forecasts

    d = development()[0]
    n = len(load_forecasts()[0])
    if FILE.exists():
        with np.load(FILE) as ev:
            assert set(ev["done"]) == set(d.series.astype(str) + "/" + d.demo)
            log = ev["events"]
    else:
        log = events(d)
    with np.load(OUT / "popgrid-local.npz") as grid:
        z = dict(grid)
    outcome = labels(z, log)
    target = OUT / "popfire-targets-local.npz"
    if target.exists():
        with np.load(target) as previous:
            for key, val in outcome.items():
                np.testing.assert_array_equal(previous[key], val)
    else:
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **outcome)
        tmp.replace(target)
    print("labels", len(outcome["r"]), np.bincount(outcome["cls"]), flush=True)
    checks = check(d, log)
    overall = summary(d, n, z, outcome)
    for pool, use in (("core", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)):
        ix = (overall.split == pool) & (overall.scope == "all")
        available = np.load(OUT / "demosound-local.npz")["available"]
        overall.loc[ix, "missing_sound"] = ((~available) & use).sum()
        overall.loc[ix, "missing_sound_pops"] = ((~available) & use)[z["r"]].sum()
        overall.loc[ix, "checked_windows"] = use.sum()
        overall.loc[ix, "checked_shots"] = checks[0, use].sum()
        overall.loc[ix, "checked_steps"] = checks[1, use].sum()
    with np.load(OUT / "popfield-local.npz") as data:
        field = {k: data[k] for k in ("r", "tick", "wall", "smoke")}
    np.testing.assert_array_equal((z["r"], z["tick"]), (field["r"], field["tick"]))
    report = forecast(d, n, z, outcome, field)
    print(report.query("scope=='all' and model=='full'").round(5).to_string(index=False))
    pd.concat([overall, report], ignore_index=True).round(7).to_csv(OUT / "popfire.csv", index=False)


if __name__ == "__main__":
    main()
