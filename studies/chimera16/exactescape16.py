"""Escaping the opening fight, development demos only.

Observe the first firearm kill, select an opponent by opening geometry and
lock that identity. Forecast once more while the 5v4 remains intact after
half a second. A one-second landmark is an overlapping sensitivity check.
Only landmarks with all nine surviving poses known are scored. Short rounds
after a landmark are retained as observed through the end. The held-map
and held-team folds score the same rounds. Intervals resample series with
predictions fixed. No causal effect, intent, actual sight or hearing is
identified. Opening-only features trained here condition on reaching the
landmark and are not deployable as unconditional forecasts at the kill.

Trade means an enemy firearm killing the opener through +128 ticks. Double
means any further opposing firearm kill by that opener through +128. Hurt
is incoming gun damage to the opener. Support counts allied gun damage to
the locked threat. A surviving opener is alive at +320 ticks or the round
end, whichever occurs first. Neither short rounds nor intervening deaths
are excluded after the landmark. The no_hp_loss check requires unchanged
HP at the landmark but does not filter training data by that condition.

Forecast gain is reference Brier minus candidate Brier. For fixed round
adjustments use a constant times the change in double minus the change in
trade probability. In outcome rows gain means realized minus expected win,
and for residual comparisons it means the contrast of such residuals.
Opening-target masks use frozen opening geometry. The new, killer_only,
enemy_only, combo, either and current_* masks instead select the highest
landmark threat. Endpoints are held separately under landmark smoke to
describe newly open rays. Aim is separate from these geometric rays.
All intervals are exploratory across multiple comparisons.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays
from recoverrace16 import binary


def labels(z, log, horizon):
    """Build exact event histories. Each shot, hit, and death stays in its round.

    Eligibility depends only on the death log through the landmark and
    available poses. Kills and damage by already dead players are excluded.
    Intervening casualties after the landmark do not invalidate a trade.
    """
    r, tick, k, v = [z[k].astype(int) for k in ("r", "tick", "killer", "victim")]
    assert (np.diff(r) > 0).all()
    n = len(r)
    history = np.zeros((n, 2, 10, 4), int)
    trade = np.full(n, -1)
    wait = np.full(n, 999)
    double = np.full(n, 999)
    incoming = np.full(n, 999)
    death = np.full(n, 999)
    next_death = np.full(n, 999)
    allyhit = np.zeros((n, 10), bool)
    for m, key in enumerate(r):
        low, high = np.searchsorted(log[:, 0], [key, key + 1])
        _, t, i, j, gun, kind, hp = log[low:high].T
        t = t - tick[m]
        killed = kind == 1
        assert not (killed & (t < 0)).any() and (killed & (t == 0)).sum() == 1
        first = np.flatnonzero(killed)[0]
        assert i[first] == k[m] and j[first] == v[m] and gun[first]
        next_death[m] = t[killed & (t > 0)].min(initial=999)
        death[m] = t[killed & (j == k[m]) & (t > 0)].min(initial=999)
        died = np.full(10, 10**7)
        np.minimum.at(died, j[killed & (j >= 0)], t[killed & (j >= 0)])
        valid = (gun > 0) & (i >= 0) & (t <= died[i])
        shot = (kind == 2) & valid
        enemy = valid & (j >= 0) & (i // 5 != j // 5)
        damage = enemy & (hp > 0) & (kind == 0)
        for c, (a, b) in enumerate(((-horizon, 0), (0, horizon))):
            window = (t > a) & (t <= b)
            for q, (flag, actors) in enumerate(((shot, i), (damage, i), (damage, j), (shot & (t > a + 8), i))):
                history[m, c, :, q] = np.bincount(actors[flag & window], minlength=10)
        after = (t > horizon) & (t <= 128)
        traded = np.flatnonzero(after & killed & enemy & (j == k[m]))
        if len(traded):
            trade[m] = i[traded[0]]
            wait[m] = t[traded[0]]
        double[m] = t[after & killed & enemy & (i == k[m])].min(initial=999)
        incoming[m] = t[after & damage & (j == k[m])].min(initial=999)
        allied = (i // 5 == k[m] // 5) & (i != k[m])
        allyhit[m, j[after & allied & damage]] = True
    return dict(
        history=history,
        wait=wait,
        trade=trade,
        double=double,
        incoming=incoming,
        death=death,
        next_death=next_death,
        allyhit=allyhit,
    )


def matrix(x):
    return np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)


def arena(d, r, clock, previous, initial, current, k, horizon):
    """Static geometry, smoke proxy and fixed-opponent movement controls.

    Freeze opposing poses while moving allies, or freeze allies alone.
    Keep the opening smoke clock for synthetic past poses, and compare
    forward updates with a landmark-smoke control to isolate motion.
    """
    team = k[:, None] // 5 == np.arange(10) // 5
    facing = initial.copy()
    facing[..., 3:5] = current[..., 3:5]
    poses = np.concatenate(
        [
            initial,
            current,
            np.where(team[:, :, None], current, initial),
            np.where(team[:, :, None], previous, initial),
            facing,
            np.where(team[:, :, None], current, initial),
            np.where(team[:, :, None], initial, current),
            initial,
        ]
    )
    clocks = np.concatenate([clock, clock + horizon / 64, clock, clock, *([clock + horizon / 64] * 4)])
    frame = d.iloc[np.tile(r, 8)].reset_index(drop=True)
    wall, smoke = rays(frame, poses, clocks)
    clear = wall & ~smoke
    angle = degrees(poses)
    distances = matrix(poses)
    assert np.isfinite(angle).all()
    block, a, dist = [list(np.split(value, 8)) for value in (clear, angle, distances)]
    # Pose update with all view angles frozen at opening.
    moved = current.copy()
    moved[..., 3:5] = initial[..., 3:5]
    block.append(block[1])
    dist.append(dist[1])
    a.append(degrees(moved))
    for hold in (team, ~team):
        mixed = current.copy()
        mixed[..., 3:5] = np.where(hold[:, :, None], initial[..., 3:5], current[..., 3:5])
        block.append(block[1])
        dist.append(dist[1])
        a.append(degrees(mixed))
    # Assign the change in facing to another living enemy while keeping
    # each player's initial orientation, position and current readiness.
    row, slot = np.where(~team & (initial[..., 5] > 0))
    other = np.roll(slot.reshape(-1, 4), 1, axis=1).ravel()
    turned = current.copy()
    turned[row, slot, 3:5] = initial[row, slot, 3:5] + (current[row, other, 3:5] - initial[row, other, 3:5])
    turned[..., 4] = turned[..., 4].clip(-89, 89)
    block.append(block[1])
    dist.append(dist[1])
    a.append(degrees(turned))
    return block, a, dist


def scene_data(z, labels, horizon):
    offsets = z["offsets"]

    def frame(t):
        (col,) = np.flatnonzero(offsets == t)
        return z["x"][:, col], z["present"][:, col]

    now, ok = frame(0)
    before, bok = frame(-horizon)
    then, present = frame(horizon)
    alive = np.arange(10) != z["victim"][:, None]
    assert ((now[..., 5] > 0) == alive).all()
    assert (ok | ~alive).all()
    known = (present | ~alive).all(1)
    stable = labels["next_death"] > horizon
    complete = (then[..., 5] > 0) == alive
    assert complete[known & stable].all()
    use = known & stable
    before = np.where((bok & (before[..., 5] > 0))[:, :, None], before, now)
    # Independent label audit against exact pose archives only. These
    # two future health flags never enter features or select the sample.
    i = np.arange(len(use))
    for mark in (128, 320):
        check, present = frame(mark)
        k = z["killer"]
        seen = present[i, k]
        np.testing.assert_array_equal(check[i, k, 5][seen] > 0, labels["death"][seen] > mark)
    return use, before[use], now[use], then[use]


def inputs(d, z, log, horizon):
    labels0 = labels(z, log, horizon)
    use, before, now, then = scene_data(z, labels0, horizon)
    lab = {key: value[use] for key, value in labels0.items()}
    r, clock, k, v = [z[name][use] for name in ("r", "clock", "killer", "victim")]
    idx = np.arange(len(r))
    ally = k[:, None] // 5 * 5 + np.arange(5)
    ally = ally[ally != k[:, None]].reshape(-1, 4)
    enemy = v[:, None] // 5 * 5 + np.arange(5)
    enemy = enemy[enemy != v[:, None]].reshape(-1, 4)
    clear, angle, distance = arena(d, r, clock, before, now, then, k, horizon)
    # Four live potential returners. Weight close enemies, favoring an
    # unobstructed ray, weapon availability and facing toward the killer.
    row = idx[:, None]

    def exposure(x, c):
        gap = distance[c][row, enemy, k[:, None]]
        view = clear[c][row, enemy, k[:, None]]
        face = angle[c][row, enemy, k[:, None]]
        aim = np.exp(-face / 18)
        other = x[row, enemy]
        ready = (other[..., 8] > 0) & (other[..., 9] == 0) & (other[..., 14] <= 0)
        hazard = np.exp(-gap / 850) * (0.2 + 0.8 * aim) * (0.3 + 0.7 * view) * (0.5 + 0.5 * ready)
        return hazard, view, aim

    start, opened, aim = exposure(now, 0)
    end, visible, facing = exposure(then, 1)
    order = start.argmax(1)
    target = enemy[idx, order]
    other = enemy[idx, (order + 1) % 4]
    prev, post = lab["history"].transpose(1, 0, 2, 3)
    won = d.win.to_numpy(int)[r] == (k < 5)

    def team_state(x, t):
        return x[row, t][:, :, [5, 6, 7]].sum(1)

    def killer_state(x):
        return x[idx, k][:, [5, 6, 7, 8, 9, 14]]

    base = np.c_[
        clock,
        k < 5,
        now[idx, k, 13],
        killer_state(now),
        team_state(now, ally),
        team_state(now, enemy),
        np.exp(-distance[0][row, ally, k[:, None]] / 700).max(1),
        np.exp(-distance[0][row, enemy, k[:, None]] / 700).max(1),
        start.max(1),
        start.mean(1),
        opened.sum(1),
        aim.max(1),
        prev[idx, k, 0],
        prev[row, ally, 0].sum(1),
        prev[row, enemy, 0].sum(1),
    ]
    speed = np.linalg.norm(then[idx, k, :2] - now[idx, k, :2], axis=1)
    oldspeed = np.linalg.norm(now[idx, k, :2] - before[idx, k, :2], axis=1)
    recovery = np.c_[
        post[idx, k, :3],
        post[row, ally, 0].sum(1),
        post[row, enemy, 0].sum(1),
        post[row, ally, 2].sum(1),
        post[row, enemy, 2].sum(1),
        now[idx, k, 5] - then[idx, k, 5],
        then[idx, k, 9],
        then[idx, k, 14],
        speed,
        oldspeed,
    ]

    def live(c):
        # Same landmark timing, smoke and weapon status under all updates.
        # Vary only which coordinates, duck and facing advance in time.
        danger, opened, face = exposure(then, c)
        return np.c_[
            danger.max(1),
            danger.mean(1),
            opened.sum(1),
            face.max(1),
            np.exp(-distance[c][row, enemy, k[:, None]] / 700).max(1),
            np.exp(-angle[c][row, k[:, None], enemy] / 18).max(1),
        ]

    def movement(c, e):
        # Frozen opponent. Positive means that the killer moved away,
        # independent of the opponent's movement and of smoke changes.
        leap = distance[c][idx, k, e] - distance[0][idx, k, e]
        open_at = clear[0][idx, e, k]
        end_open = clear[c][idx, e, k]
        lost = open_at & ~end_open
        gained = ~open_at & end_open
        return leap, open_at, lost, gained

    def support(c, e, state, act):
        other = state[row, ally]
        sight = clear[c][row, ally, e[:, None]]
        offset = angle[c][row, ally, e[:, None]]
        nearby = np.exp(-distance[c][row, ally, e[:, None]] / 850)
        aim = np.exp(-offset / 18)
        armed = (other[..., 8] > 0) & (other[..., 9] == 0) & (other[..., 14] == 0)
        possible = sight & (offset <= 24) & armed
        score = nearby * aim * (0.3 + 0.7 * sight) * (0.4 + 0.6 * armed)
        return np.c_[possible.any(1), score.max(1), (score * (act[row, ally, 0] > 0)).max(1)]

    def change(e, prior=False):
        c = 3 if prior else 2
        leap, opened, lost, gained = movement(c, e)
        if prior:
            leap = -leap
            lost, gained = gained, lost
        # A loss of line can occur from strafing or crouching without
        # radial retreat. Keep line loss and distance effects separate.
        return np.c_[leap, opened, lost, gained, leap * opened]

    def cover(e):
        start_backup = support(0, e, now, prev)
        active = support(1, e, then, post)
        frozen = support(2, e, then, post)
        leave, _, lost, _ = movement(2, e)
        return np.c_[
            start_backup[:, 1],
            active,
            frozen[:, 1],
            frozen[:, 1] - start_backup[:, 1],
            lost * active[:, 1],
            leave * active[:, 1],
        ]

    approach = change(target)
    past = change(target, True)
    backing = cover(target)
    c = np.c_[base, recovery, past]
    state = np.c_[c, live(1)]
    features = dict(
        opening=base,
        activity=c,
        move=np.c_[c, approach],
        wrong=np.c_[c, change(other)],
        current=state,
        old_killer_aim=np.c_[c, live(9)],
        old_enemy_aim=np.c_[c, live(10)],
        rotated_enemy_turn=np.c_[c, live(11)],
        angle_only=np.c_[c, live(4)],
        motion_only=np.c_[c, live(8)],
        freeze_both=np.c_[c, live(7)],
        advance_killer=np.c_[c, live(5)],
        advance_enemy=np.c_[c, live(6)],
        escape=np.c_[state, approach],
        coupled=np.c_[state, approach, backing],
        different=np.c_[state, approach, cover(other)],
    )
    leap, exposed, lost, gained = movement(2, target)
    backed = backing[:, 1] > 0
    retreat = leap >= horizon
    fire = post[idx, k, 3] > 0
    # At the instant of death the killer often has bullets still in a
    # burst. "Fire" counts any later discharge from tick 9 to the landmark.
    # Only for a threat selected at landmark, classify newly clear rays
    # by whether either endpoint's pose change suffices on its own.
    # Keep current smoke in all four comparisons.
    final = enemy[idx, end.argmax(1)]

    def lane(c):
        return clear[c][idx, final, k]

    new = ~lane(7) & lane(1)
    killer_moved = new & lane(5) & ~lane(6)
    enemy_moved = new & ~lane(5) & lane(6)
    masks = dict(
        all=np.ones(len(r), bool),
        exposed=exposed,
        closed=lost,
        stayed=exposed & ~lost,
        new=new,
        killer_only=killer_moved,
        enemy_only=enemy_moved,
        combo=new & ~lane(5) & ~lane(6),
        either=new & lane(5) & lane(6),
        current_clear=lane(1),
        current_blocked=~lane(1),
        covered=backed,
        uncovered=~backed,
        retreat=retreat,
        forward=leap <= -horizon,
        quiet=~fire,
        fire=fire,
        closed_cover=lost & backed,
        closed_alone=lost & ~backed,
        left_quiet=(lost | retreat) & ~fire,
        left_fire=(lost | retreat) & fire,
        held_quiet=~(lost | retreat) & ~fire,
        held_fire=~(lost | retreat) & fire,
    )
    result = dict(
        trade=lab["trade"] >= 0,
        double=lab["double"] <= 128,
        hurt=lab["incoming"] <= 128,
        survive=lab["death"] > 320,
        win=won,
        support=lab["allyhit"][idx, target],
    )
    audit = dict(
        final_took=lab["trade"] == final,
        final_here=target == final,
        took=lab["trade"] == target,
        nearest=lab["trade"] == enemy[idx, distance[0][row, enemy, k[:, None]].argmin(1)],
        breakline=lost,
        retreat=retreat,
        fire=fire,
        cover=backed,
        prior=past[:, 0],
        movement=leap,
        unchanged=~(now[..., 5] != then[..., 5]).any(1),
        short=z["remaining"][use] < 320,
        lived2=lab["death"] > 128,
        early=lab["wait"] <= horizon + 16,
    )
    return r, features, result, masks, audit


def score(d, n, r, features, results, split):
    use = (r >= n) == (split == "extra")
    held = np.zeros(len(r), int)
    scores = {}
    for a, b in sets(d, n, r, split):
        assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
        held[b] += 1
        for label, y in results.items():
            for name, x in features.items():
                if name in ("old_killer_aim", "old_enemy_aim", "rotated_enemy_turn") and label != "trade":
                    continue
                if name in (
                    "advance_killer",
                    "advance_enemy",
                    "freeze_both",
                    "angle_only",
                    "motion_only",
                ) and label not in ("trade", "hurt"):
                    continue
                scores.setdefault((label, name), np.full(len(r), np.nan))[b] = binary(x, y, a, b)
    np.testing.assert_array_equal(held, use)
    for p in scores.values():
        assert np.isfinite(p[use]).all() and np.isnan(p[~use]).all()
    return use, scores


def summarise(d, n, horizon, r, x, targets, masks, audit, split):
    use, p = score(d, n, r, x, targets, split)
    base = dict(split=split, landmark=horizon)
    diff = setup(d, r[use])
    reference = {
        "opening": "opening",
        "activity": "opening",
        "move": "activity",
        "wrong": "activity",
        "current": "activity",
        "old_killer_aim": "current",
        "old_enemy_aim": "current",
        "rotated_enemy_turn": "current",
        "angle_only": "current",
        "motion_only": "current",
        "freeze_both": "current",
        "advance_killer": "current",
        "advance_enemy": "current",
        "escape": "current",
        "coupled": "escape",
        "different": "escape",
    }
    for label, y in targets.items():
        for name, ref in reference.items():
            if (label, name) not in p:
                continue
            pred = p[label, name][use]
            loss = (pred - y[use]) ** 2
            control = (p[label, ref][use] - y[use]) ** 2
            row = dict(
                **base,
                scope="forecast",
                label=label,
                model=name,
                reference=ref,
                n=use.sum(),
                count=y[use].sum(),
                actual=y[use].mean(),
                prob=pred.mean(),
                brier=loss.mean(),
                **diff(control - loss),
            )
            if name in ("coupled", "move"):
                wrong = "different" if name == "coupled" else "wrong"
                delta = diff((p[label, wrong][use] - y[use]) ** 2 - loss)
                row.update(vs_wrong=delta["gain"], wrong_low=delta["low"], wrong_high=delta["high"])
            yield row

    # Test whether the trade signal appears before further HP loss, and
    # whether fixed risk updates improve the killer side's win forecast.
    clean = use & audit["unchanged"]
    for name in (
        "current",
        "advance_killer",
        "advance_enemy",
        "motion_only",
        "angle_only",
        "old_killer_aim",
        "old_enemy_aim",
        "rotated_enemy_turn",
    ):
        ref = "activity" if name == "current" else "current"
        y = targets["trade"][clean]
        est = p["trade", name][clean]
        loss = (est - y) ** 2
        yield dict(
            **base,
            scope="no_hp_loss",
            label="trade",
            model=name,
            reference=ref,
            n=clean.sum(),
            count=y.sum(),
            actual=y.mean(),
            prob=est.mean(),
            brier=loss.mean(),
            **setup(d, r[clean])((p["trade", ref][clean] - y) ** 2 - loss),
        )
    y = targets["win"][use]
    prior = p["win", "activity"][use]
    for name in ("current", "coupled"):
        offset = (p["double", name] - p["double", "activity"] - p["trade", name] + p["trade", "activity"])[use]
        for scale in (0.10, 0.20):
            pred = np.clip(prior + offset * scale, 0, 1)
            loss = (pred - y) ** 2
            yield dict(
                **base,
                scope="fixed",
                label="win",
                model=name + "_" + str(scale),
                reference="activity",
                n=use.sum(),
                count=y.sum(),
                actual=y.mean(),
                prob=pred.mean(),
                brier=loss.mean(),
                **diff((prior - y) ** 2 - loss),
            )

    # Retrospective groups. A shot does not establish intention to pursue.
    # Residuals use held opening-only estimates trained on the same cohort.
    if split == "teams":
        return
    for key, mask in masks.items():
        m = use & mask
        if not m.any():
            continue
        row = dict(**base, scope="observed", model=key, n=m.sum())
        for label, y in targets.items():
            row[label] = y[m].sum()
        for label, val in audit.items():
            row[label] = val[m].mean() if label in ("prior", "movement") else val[m].sum()
        for label in ("trade", "win", "double"):
            est = p[label, "opening"][m]
            row[label + "_expected"] = est.sum()
        yield row

    # Survival and second kills are outcomes, never predictor inputs.
    # Keep both early deaths and deaths just after a second kill.
    for horizon_label, survive in (("2s", audit["lived2"]), ("5s", targets["survive"])):
        for group, mask in {
            "survived_double": survive & targets["double"],
            "survived_no_double": survive & ~targets["double"],
            "died_double": ~survive & targets["double"],
            "died_no_double": ~survive & ~targets["double"],
        }.items():
            m = mask & use
            if not m.any():
                continue
            expected = p["win", "opening"][m]
            yield dict(
                **base,
                scope="outcome_" + horizon_label,
                model=group,
                n=m.sum(),
                actual=targets["win"][m].mean(),
                prob=expected.mean(),
                win=targets["win"][m].sum(),
                short=audit["short"][m].sum(),
                **setup(d, r[m])(targets["win"][m] - expected),
            )

    # Standardized against held opening-only predictions. This removes
    # predictable baseline risk but cannot remove unobserved confounding.
    cases = {
        "killer_vs_enemy": (masks["killer_only"] | masks["enemy_only"], masks["killer_only"]),
        "break_vs_stay": (masks["exposed"], masks["closed"]),
        "away_vs_forward": (masks["retreat"] | masks["forward"], masks["retreat"]),
        "left_vs_held_quiet": (masks["quiet"], masks["left_quiet"]),
        "left_vs_held_fire": (masks["fire"], masks["left_fire"]),
        "cover_if_left": (masks["left_quiet"] | masks["left_fire"], masks["covered"]),
        "fire_vs_quiet": (masks["all"], masks["fire"]),
        "fire_vs_quiet_clean": (audit["unchanged"], masks["fire"]),
    }
    for key, (group, yes) in cases.items():
        m = use & group
        treated = m & yes
        baseline = m & ~yes
        if min(treated.sum(), baseline.sum()) < 8:
            continue
        g = pd.factorize(d.series.iloc[r[m]])[0]
        size = g.max() + 1
        boot = np.random.default_rng(16).multinomial(size, np.full(size, 1 / size), size=10000)

        def contrast(val, yes=yes, m=m, g=g, boot=boot, treated=treated, baseline=baseline):
            def group_mean(keep):
                count = boot @ np.bincount(g, weights=keep)
                total = boot @ np.bincount(g, weights=val[m] * keep)
                return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)

            gains = group_mean(yes[m]) - group_mean(~yes[m])
            lo, hi = np.nanquantile(gains, [0.025, 0.975])
            return dict(gain=val[treated].mean() - val[baseline].mean(), low=lo, high=hi)

        for label in ("trade", "double", "win", "survive"):
            y = targets[label]
            residual = y - p[label, "opening"]
            yield dict(
                **base,
                scope="residual",
                model=key,
                label=label,
                n=treated.sum(),
                n_other=baseline.sum(),
                actual=y[treated].mean(),
                other=y[baseline].mean(),
                **contrast(residual),
            )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "exactgrid-local.npz") as table:
        z = dict(table)
    with np.load(OUT / "popfire-local.npz") as table:
        log = table["events"]
    rows = []
    for horizon in (32, 64):
        r, features, results, masks, audit = inputs(d, z, log, horizon)
        for split in ("maps", "teams", "extra"):
            rows.extend(summarise(d, n, horizon, r, features, results, masks, audit, split))
    report = pd.DataFrame(rows)
    report.round(7).to_csv(OUT / "exactescape.csv", index=False)
    print(
        report.query("scope=='observed' and landmark==32")[
            ["split", "model", "n", "trade", "double", "win", "took", "nearest", "trade_expected", "win_expected"]
        ]
        .round(2)
        .to_string(index=False)
    )
    print(
        report.query(
            "scope=='forecast' and model in ['move','escape','coupled'] and label in ['trade','win'] and landmark==32"
        )[["split", "label", "model", "n", "brier", "gain", "low", "high", "vs_wrong"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
