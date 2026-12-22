"""Iolite. Which surviving teammate trades a kill across a prior screen?

At an opposing gun death, keep an active round with the killer and at
least one opponent alive. Before the death, an active smoke must have
crossed a wall-clear ray between the two participants. Use (a) Camellia
poses 16 ticks before impact or (b) a regular Teak preplant screen
strictly before the kill and within 320 ticks. The latter requires nominal
viewport and no flash in at least one crossed direction, and a unique
crossing center. The closer sample uses any such crossing, with no view
or flash restriction. At tied deaths of the same killer, retain the
first qualifying victim. No filtering on later events, discharge,
survival or time to round end. The decision is after the kill.

Fixed primary before scoring. Sum six squared probability errors per
clock for the five victim-side slots (victim gets zero) and no
return kill. Forecast an opposing gun kill of this killer on ticks 1..128,
even after another kill, using only surviving slots as candidates. Compare
Relay versus Lane in strict development folds excluding event, map and
both teams. Lane knows gear, aim, shot and damage history, proximity to
the victim, utility, current lines and feasible route probes. Relay adds
whether that particular teammate also had a geometric line through the
same smoke toward this killer at the earlier observations and alignment.
Rotate preserves membership counts while shifting helper slots among the
survivors. Recent and Pause drop one history. Distance uses only a small
set of current resources, proximity and clock. Never infer an individual's
perception or intent from these spectator-only replay proxies.

For derived comparisons, first hit names the unique surviving opponent
first dealing gun HP to the killer in the horizon. Late retains the whole
cohort and requires a return kill at 64..128. All other cases count as
null. Active includes prior aim and line state, Full also includes
shared-screen flags. Basic_relay adds the same flags to Distance.
Urgent adds current interactions of readiness and shot with open lines.

Exploratory update after primary scoring at +16 ticks. Restrict to
ongoing rounds with unchanged live roster at update, retaining the
original +128 endpoint. Refit Held (kill-time Lane), Events (Held with
updated HP, weapon status, new discharges and steps plus
a refreshed half-second damage history), Turn (Events
with updated aim, range and position changes), Sight (Turn with current
views), Open (Sight ignoring smoke in updated views), Peer (Sight with
updated views from another survivor), and History (Sight plus Relay
flags). No information later than +16 enters any update. These selected
updates are comparable to each other only. A hit by +16 is admissible
and is counted as an observed action, never as a subsequent trade. The
late update requires +80 through +128 for one second of remaining lead.
Solo requires no prior shared helper. In membership analyses, forecast
the historical helper subset by summing its held individual chances.
After observing Open versus Sight, Fade estimates permeability using
the youngest covering smoke: fixed ramp from age 20 to 21 at the new
forecast. Early shifts the ramp five seconds earlier. Hybrid keeps both
open and masked angles. These choices are exploratory. Swap fixes trade
probability at Lane or Sight and substitutes only
the alternate model's normalized name distribution. Trades_only is
retrospective conditional scoring on actual traders, excluded from
the regular scores. Map, team and extra tests overlap with strict.
Short rounds count as seen. Positive gains reduce Brier. Fixed
ridge 100 after fold-local scaling. Alerts use the highest named score
at the first qualifying clock per round. Intervals resample whole series
at fixed predictions. Refits overlap. All panels are development only.
"""

import numpy as np
import pandas as pd
from dahliacue16 import samples
from dahliagrid16 import grid
from ebonycue16 import events
from gapfresh16 import rotate
from history16 import OUT
from islegrid16 import SPLITS
from peonycue16 import slot
from perception16 import frame
from quincecue16 import conditional
from teakcue16 import crossing, stats


def recent(z):
    # Identify actual common centers rather than independent binary masks.
    t = z["frame"].copy()
    t["seconds"] = np.maximum(z["seconds"] - 0.25, 0.0)
    e = events(t)
    e = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    lag = z["geom"][:, 0]
    killer = z["i"]
    victim = z["j"]
    row = np.arange(len(killer))
    wall = (lag[row, :, killer, 1] > 0) | (lag[row, killer, :, 1] > 0)
    any_smoke = (lag[row, :, killer, 2] > 0) | (lag[row, killer, :, 2] > 0)
    test = np.zeros_like(wall)
    common = np.zeros_like(test)
    age = np.zeros(len(killer))
    for start in range(0, len(e), 1500):
        det = e[start : start + 1500]
        h = det[:, 0].astype(int)
        m = np.arange(len(h))
        yes = crossing(z["x"][h, 0], det[:, 3:6])[0]
        line = (yes[m, :, killer[h]] & (lag[h, :, killer[h], 1] > 0)) | (
            yes[m, killer[h]] & (lag[h, killer[h], :, 1] > 0)
        )
        np.logical_or.at(test, h, line)
        use = line[m, victim[h]]
        np.logical_or.at(common, h[use], line[use])
        np.maximum.at(age, h[use], det[use, 1])
    np.testing.assert_array_equal(test, any_smoke)
    return test[row, victim], common & z["ok"], age


def regular(z):
    # Expand Teak by unique event, keeping the unordered opposing slots.
    n = len(z["i"])
    paired = np.zeros(n, bool)
    helpers = np.zeros((n, 10), bool)
    previous = np.zeros((n, 10))
    delay = np.zeros(n)
    age = np.zeros(n)
    with np.load(OUT / "teakcue-local.npz") as t:
        snap = t["k"]
        i, j = t["i"], t["j"]
        tick = t["tick"]
        ages = t["age"]
        xyz = t["xyz"]
        x = t["x"]
    with np.load(OUT / "estuarygrid-local.npz") as f:
        first = f["r"][snap]
        np.testing.assert_array_equal(tick, f["tick"][snap])
    from competition16 import degrees

    aim = np.exp(-degrees(x) / 15)
    _, g = np.unique(np.c_[snap, ages, xyz], axis=0, return_inverse=True)
    for m, (r, time, k, v) in enumerate(z["kills"]):
        use = (first == r) & (tick < time) & (tick >= time - 320) & (i == min(k, v)) & (j == max(k, v))
        if not use.any():
            continue
        assert use.sum() == 1
        h = use.argmax()
        paired[m] = True
        delay[m] = (time - tick[h]) / 64
        age[m] = ages[h]
        allied = (g == g[h]) & ((i == k) | (j == k))
        helpers[m, (i + j)[allied] - k] = True
        previous[m] = aim[h, :, k]
    return paired, helpers & z["ok"], delay, age, previous


def setup():
    z = samples()
    near, short, age = recent(z)
    old, back, delay, prior_age, oldaim = regular(z)
    use = np.flatnonzero(z["active"] & (near | old))
    _, ix = np.unique(z["kills"][use, :3], axis=0, return_index=True)
    use = use[ix]
    b = {key: z[key][use] for key in ("i", "j", "x", "ok", "r", "tick", "seconds", "pulse", "nav", "geom", "weapon")}
    b.update(
        frame=z["frame"].iloc[use].reset_index(drop=True),
        flags={key: (z["train"][key][:, use], z["test"][key][:, use]) for key in SPLITS},
        near=near[use],
        short=short[use],
        age=age[use],
        old=old[use],
        back=back[use],
        delay=delay[use],
        prior_age=prior_age[use],
        oldaim=oldaim[use],
    )
    b["shared"] = b["short"] | b["back"]
    b["next"] = grid(z)[use, 5]
    with np.load(OUT / "dahliaframe-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        b["updated"] = f["h"][use, 0]
    b["stable"] = (z["remaining"][use] > 16) & ((b["x"][:, 1, :, 5] > 0) == (b["next"][:, :, 5] > 0)).all(1)
    n = len(use)
    who = np.full(n, 5)
    hit = who.copy()
    when = np.full(n, 999)
    first = when.copy()
    repeat = when.copy()
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    for h in range(n):
        rr, t, k, _ = z["kills"][use[h]]
        lo, hi = np.searchsorted(e[:, 0], [rr, rr + 1])
        _, tick, i, j, gun, kind, damage = e[lo:hi].T
        dt = tick - t
        opposing = (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (dt >= 1) & (dt <= 128)
        answer = opposing & (kind == 1) & (j == k)
        repeat[h] = dt[opposing & (kind == 1) & (i == k)].min(initial=999)
        if answer.any():
            assert answer.sum() == 1
            q = answer.argmax()
            assert b["ok"][h, i[q]]
            who[h] = i[q] % 5
            when[h] = dt[q]
        hurt = opposing & (kind == 0) & (j == k) & (damage > 0)
        if hurt.any():
            first[h] = dt[hurt].min()
            actors = np.unique(i[hurt & (dt == first[h])])
            if len(actors) == 1:
                assert b["ok"][h, actors[0]]
                hit[h] = actors[0] % 5
    b.update(when=when, first=first, repeat=repeat)
    b["target"] = dict(
        trade=who, late=np.where(when >= 64, who, 5), hit=hit, update=who, long=np.where(when >= 80, who, 5)
    )
    b["u"], b["slot"] = np.where(b["ok"])
    b["w"] = b["slot"] % 5
    print(
        "all near prior shared trade hit delayed",
        n,
        b["near"].sum(),
        b["old"].sum(),
        b["shared"].any(1).sum(),
        (who < 5).sum(),
        (hit < 5).sum(),
        (b["target"]["late"] < 5).sum(),
        flush=True,
    )
    return b


def ages_at_update(b):
    t = b["frame"].copy()
    t["seconds"] = b["seconds"] + 0.25
    e = events(t)
    e = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    age = np.full(b["updated"].shape[:3], 999.0)
    for start in range(0, len(e), 1000):
        section = e[start : start + 1000]
        idx = section[:, 0].astype(int)
        use = crossing(b["next"][idx], section[:, 3:6])[0]
        np.minimum.at(age, idx, np.where(use, section[:, 1, None, None], 999.0))
    check = b["stable"]
    geom = b["updated"][check]
    np.testing.assert_array_equal((age[check] < 999) & (geom[:, :, :, 1] > 0), geom[:, :, :, 2])
    return age


def designs(b):
    row = b["u"]
    help = b["slot"]
    i = b["i"][row]
    j = b["j"][row]
    x = b["x"][:, 1]
    old = b["x"][:, 0]
    g = b["geom"][:, 1]
    p = b["geom"][:, 0]
    pulse = b["pulse"][:, 0]
    nav = b["nav"]

    def equipment(a):
        place = x[row, a]
        return np.c_[
            place[:, 5] / 100,
            place[:, 6] > 0,
            place[:, 7] / 5000,
            (place[:, 8] > 0) & (place[:, 9] == 0) & (b["weapon"][row, 1, a] != ""),
            np.minimum(place[:, 8], 12),
            place[:, 14] > 0,
        ]

    def norm(q):
        return np.linalg.norm(q, axis=-1)

    def align(q, r):
        return ((q * r).sum(1) / (norm(q) * norm(r)).clip(1)).clip(-1, 1)

    pos = x[:, :, :3]
    delta = pos - old[:, :, :3]
    helper = pos[row, help]
    killer = pos[row, i]
    victim = old[row, j, :3]
    dist = norm(helper - victim)
    current = g[row, help, i]
    opposing = g[row, i, help]
    other = b["ok"].sum(1)
    ready = equipment(help)
    young = b["age"][row]
    linked = b["prior_age"][row]
    distance = np.c_[
        i < 5,
        other[row],
        b["seconds"][row],
        current[:, 0],
        np.exp(-dist / 300),
        ready,
        equipment(i),
        b["near"][row],
        b["old"][row],
        b["delay"][row],
        young / 22,
        linked / 22,
        np.clip(young - 19, 0, 1),
    ]
    speed = delta[row, help]
    drift = delta[row, i]
    foe = (x[row, :, 5] > 0) & ~b["ok"][row] & (np.arange(10) != i[:, None])
    risk = (g[row, :, help, 6] * foe).max(1)
    view = current[:, 3]
    fire = pulse[row, help]
    other_shots = pulse[row, i]
    occupation = np.c_[
        current[:, [1, 2, 3, 4, 5, 6]],
        opposing[:, [3, 4, 6]],
        fire[:, [0, 3, 6, 7, 8]],
        other_shots[:, [2, 6]],
        risk,
        align(victim - killer, helper - killer),
        norm(speed),
        norm(drift),
        align(speed, killer - helper),
        align(drift, helper - killer),
        nav[row, help][:, [0, 3, 4]],
    ]
    lane = np.c_[distance, occupation]
    peer = rotate(b["ok"])[row, help]

    def roles(q):
        a, bk = b["short"][row, q], b["back"][row, q]
        aim = p[row, q, i, 4]
        focus = b["oldaim"][row, q]
        return (np.c_[a, a * aim], np.c_[bk, bk * focus])

    recent_view, prior_view = roles(help)
    old_line = p[row, help, i]
    old_opp = p[row, i, help]
    old_context = np.c_[old_line[:, [1, 2, 3, 4, 6]], old_opp[:, [3, 4]], b["oldaim"][row, help]]
    active = np.c_[lane, old_context]
    both = np.c_[recent_view, prior_view]
    used = np.c_[lane, both]
    now = b["next"]
    geom = b["updated"]
    action = b["pulse"][row, 1, help]
    emission = b["pulse"][row, 1, i]
    after = now[row, help]
    duel = now[row, i]
    events = np.c_[lane, after[:, [5, 8, 9, 14]], duel[:, [5, 8, 9, 14]], action[:, [1, 4, 7, 8]], emission[:, 1]]
    vision = frame(now, now[..., 10] > 0)[1] & (geom[:, :, :, 1] > 0) & (now[:, :, 14, None] <= 0)
    np.testing.assert_array_equal(vision & ~(geom[:, :, :, 2] > 0), geom[:, :, :, 3])
    present = geom[row, help, i]
    closing = geom[row, i, help]
    move = after[:, :3] - helper
    turn = np.c_[
        events,
        present[:, [0, 4, 5]],
        closing[:, 4],
        norm(move),
        align(move, killer - helper),
        norm(duel[:, :3] - killer),
    ]
    age = ages_at_update(b)

    def sight(h, strip=False, fade=None):
        lines = vision if strip else geom[:, :, :, 3]
        if fade is not None:
            lines = vision * np.clip(age - fade, 0, 1)
        active = lines[row, h, i]
        return np.c_[turn, active, lines[row, i, h], active * present[:, 4]]

    exposed = sight(help)
    updates = dict(
        held=lane,
        events=events,
        turn=turn,
        sight=exposed,
        peer=sight(peer),
        open=sight(help, True),
        history=np.c_[exposed, both],
        fade=sight(help, fade=20),
        early=sight(help, fade=15),
        hybrid=np.c_[exposed, sight(help, True)[:, -3:]],
    )
    assert (b["when"][b["stable"]] > 16).all()
    return updates, dict(
        distance=distance,
        lane=lane,
        relay=used,
        rotate=np.c_[lane, *roles(peer)],
        recent=np.c_[lane, recent_view],
        pause=np.c_[lane, prior_view],
        active=active,
        full=np.c_[active, both],
        full_rotate=np.c_[active, *roles(peer)],
        basic_relay=np.c_[distance, both],
        urgent=np.c_[
            used,
            view * ready[:, 3],
            view * fire[:, 0],
            current[:, 6] * ready[:, 3],
            view * (1 - old_line[:, 3]),
            current[:, 4] - old_line[:, 4],
            fire[:, 0] * current[:, 4],
            nav[row, help, 0] * ready[:, 3],
        ],
    )


def forecasts(b, s, packed):
    updates, x = packed
    tr, te = b["flags"][s]
    test = te.any(0)
    assert (te.sum(0) <= 1).all()
    frame = b["frame"]
    tasks = dict(
        trade=list(x),
        hit=["lane", "relay", "rotate", "active", "full"],
        late=["lane", "relay", "rotate", "active", "full"],
    )
    bank = {key: {name: np.zeros((len(test), 6)) for name in values} for key, values in tasks.items()}
    bank["update"] = {key: np.zeros((len(test), 6)) for key in updates}
    bank["long"] = {key: np.zeros((len(test), 6)) for key in ("events", "sight", "history")}
    for train, held in zip(tr, te, strict=True):
        if not held.any():
            continue
        assert not np.intersect1d(frame.series[train], frame.series[held]).size
        if s == "strict":
            for key in ("event", "map"):
                assert not np.intersect1d(frame[key][train], frame[key][held]).size

            def teams(m):
                return set("|".join(frame.pair[m].unique()).split("|"))

            assert not teams(train) & teams(held)
        for name, models in bank.items():
            refreshed = name in ("update", "long")
            data = updates if refreshed else x
            fit = train & b["stable"] if refreshed else train
            check = held & b["stable"] if refreshed else held
            if not check.any():
                continue
            for model, p in models.items():
                p[check] = conditional(data[model], fit, check, b, b["target"][name], penalty=100)
    ok = b["ok"][:, :5] | b["ok"][:, 5:]
    for name, models in bank.items():
        for p in models.values():
            np.testing.assert_allclose(p.sum(1), test & b["stable"] if name in ("update", "long") else test)
            assert not p[:, :5][~ok].any()
    return test, bank


def label_members(b, key):
    joint = b[key]
    return np.c_[joint[:, :5] | joint[:, 5:], np.zeros(len(joint), bool)]


def metrics(b, s, test, bank, rows):
    for task, models in bank.items():
        if task in ("update", "long"):
            ok = test & b["stable"]
            pairs = [("events", "sight"), ("sight", "history")]
            if task == "update":
                pairs.extend(
                    [
                        ("held", "events"),
                        ("held", "sight"),
                        ("turn", "sight"),
                        ("peer", "sight"),
                        ("open", "sight"),
                        ("sight", "fade"),
                        ("open", "fade"),
                        ("early", "fade"),
                        ("open", "hybrid"),
                    ]
                )
        else:
            ok = test
            pairs = [("lane", "relay"), ("rotate", "relay"), ("active", "full")]
            if task == "trade":
                pairs.extend(
                    [
                        ("distance", "basic_relay"),
                        ("distance", "lane"),
                        ("lane", "active"),
                        ("full_rotate", "full"),
                        ("lane", "recent"),
                        ("lane", "pause"),
                        ("relay", "urgent"),
                    ]
                )
        y = np.eye(6)[b["target"][task]]
        for ref, key in pairs:
            masks = dict(all=ok)
            share = label_members(b, "shared")
            if task == "trade" and (ref, key) in [("lane", "relay"), ("active", "full"), ("distance", "lane")]:
                masks.update(
                    shared=share.any(1) & ok, solo=~share.any(1) & ok, recent_only=ok & ~b["old"], regular=ok & b["old"]
                )
            if task == "update" and ref in ("events", "held", "sight") and key in ("sight", "history"):
                masks.update(shared=share.any(1) & ok)
            for scope, m in masks.items():
                if m.sum() < 2:
                    continue
                a = models[ref][m]
                p = models[key][m]
                target = y[m]
                forecast = 1 - p[:, -1]
                success = 1 - target[:, -1]
                error = abs(np.bincount((forecast * 10).astype(int).clip(0, 9), forecast - success)).sum() / len(p)
                raw = ((target - a) ** 2).sum(1)
                loss = ((target - p) ** 2).sum(1)
                top = p[:, :5].argmax(1)
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=m.sum(),
                        events=success.sum(),
                        rate=success.mean(),
                        forecast=forecast.mean(),
                        ece=error,
                        top=(top == b["target"][task][m]).sum(),
                        base=raw.mean(),
                        score=loss.mean(),
                        gain=(raw - loss).mean(),
                        base_any=np.mean((target[:, -1] - a[:, -1]) ** 2),
                        score_any=np.mean((success - forecast) ** 2),
                        **stats(b["frame"].iloc[m], raw - loss),
                    )
                )


def cal(b, test, bank, rows):
    row = np.arange(len(test))
    view = b["geom"][row, 1, :, b["i"], 3] > 0
    later = b["updated"][row, :, b["i"], 3] > 0
    for task in ("trade", "update"):
        ok = test if task == "trade" else test & b["stable"]
        keys = ("distance", "lane", "relay") if task == "trade" else ("held", "sight", "history")
        y = b["target"][task]
        for group in ("shared", "short", "back"):
            candidates = b[group]
            shared = label_members(b, group)
            alive = shared.any(1)
            open_now = (view & candidates).any(1)
            open_after = (later & candidates).any(1)
            bands = dict(any=ok & alive)
            if group == "shared":
                bands.update(visible=ok & open_now, hidden=ok & alive & ~open_now, absent=ok & ~alive)
                if task == "update":
                    bands.update(opens=ok & ~open_now & open_after, still_closed=ok & alive & ~open_now & ~open_after)
            for scope, m in bands.items():
                hit = y[m] < 5
                same = shared[m, y[m]]
                for key in keys:
                    p = bank[task][key][m]
                    amount = 1 - p[:, -1]
                    named = (p * shared[m]).sum(1)
                    rows.append(
                        dict(
                            task=task + "_review",
                            split="strict",
                            scope=group + "_" + scope,
                            model=key,
                            n=m.sum(),
                            events=hit.sum(),
                            rate=hit.mean(),
                            forecast=amount.mean(),
                            by_member=same.sum(),
                            expected_member=named.sum(),
                            residual=(hit - amount).mean(),
                            **stats(b["frame"].iloc[m], hit - amount),
                        )
                    )


def choose(b, p, test, threshold):
    score = p[:, :5].max(1)
    h = np.flatnonzero(test & (score >= threshold))
    rank = h[np.lexsort((b["j"][h], b["i"][h], -score[h], b["tick"][h], b["r"][h]))]
    return rank[np.unique(b["r"][rank], return_index=True)[1]]


def report(b, test, bank, s, rows):
    for task, keys, level in (
        ("trade", ("lane", "relay"), 0.3),
        ("update", ("held", "sight", "open", "fade", "history"), 0.3),
        ("hit", ("lane", "relay"), 0.4),
        ("late", ("lane", "relay"), 0.1),
        ("long", ("sight",), 0.1),
    ):
        y = b["target"][task]
        lag = 16 if task in ("update", "long") else 0
        valid = test & b["stable"] if lag else test
        lead = (b["first"] if task == "hit" else b["when"]) - lag
        for key in keys:
            p = bank[task][key]
            h = choose(b, p, valid, level)
            if not len(h):
                continue
            guess = p[h, :5].argmax(1)
            yes = guess == y[h]
            member = label_members(b, "shared")[h, guess]
            ci = stats(b["frame"].iloc[h], yes.astype(float))
            rows.append(
                dict(
                    task=task + "_call",
                    split=s,
                    scope="first",
                    model=key,
                    n=len(h),
                    events=(y[h] < 5).sum(),
                    threshold=level,
                    forecast=p[h, guess].mean(),
                    top=yes.sum(),
                    rate=yes.mean(),
                    low=ci.get("series_low"),
                    high=ci.get("series_high"),
                    shared=member.sum(),
                    by_member=(member & yes).sum(),
                    median=np.median(lead[h][yes]) / 64 if yes.any() else np.nan,
                    delayed=(yes & (lead[h] >= 64)).sum(),
                    early=(yes & (lead[h] < 32)).sum(),
                )
            )


def examples(b, bank, test):
    who = b["target"]["trade"]
    kind = label_members(b, "shared")
    shared = (who < 5) & kind[np.arange(len(test)), who]
    stable = b["stable"] & test
    group = bank["trade"]
    refresh = bank["update"]
    all_h = np.arange(len(test))
    h = group["lane"][:, :5].argmax(1)
    t = refresh["sight"][:, :5].argmax(1)
    lane = group["lane"][all_h, h]
    relay = group["relay"][all_h, h]
    earlier = refresh["held"][all_h, t]
    fresh = refresh["sight"][all_h, t]

    def name(m, k):
        return slot(k + 5 * (b["j"][m] // 5)) if k < 5 else "none"

    for tag, group, delta in [
        ("late", shared & test & (b["when"] >= 64), lane),
        ("surname", test & ~shared & kind[all_h, h], relay),
        ("changed", stable & shared & (t == who), fresh - earlier),
        ("miss", stable & (t != who), fresh),
    ]:
        pick = np.flatnonzero(group)
        for m in pick[np.argsort(-delta[pick])[:3]]:
            d = b["frame"].iloc[m]
            print(
                tag,
                d["pair"],
                d["map"],
                "round",
                d["round"],
                "r",
                b["r"][m],
                "tick",
                b["tick"][m],
                slot(b["i"][m]),
                ">",
                slot(b["j"][m]),
                "near/back",
                "/".join(slot(s) for s in np.flatnonzero(b["short"][m])),
                "/".join(slot(s) for s in np.flatnonzero(b["back"][m])),
                "pick",
                name(m, h[m]),
                "odds",
                np.round([lane[m], relay[m]], 3),
                "updated",
                name(m, t[m]) if stable[m] else "-",
                np.round([earlier[m], fresh[m]], 3) if stable[m] else "-",
                "outcome",
                name(m, who[m]),
                b["when"][m],
                "hit",
                b["first"][m],
                "repeat",
                b["repeat"][m],
            )


def swap(b, test, bank, s, rows):
    """Keep original occurrence fixed and vary only the helper assignment."""
    for task, base, extra in (("trade", "lane", "relay"), ("update", "sight", "history")):
        x = bank[task][base]
        y = bank[task][extra]
        u = 1 - x[:, 5]
        v = 1 - y[:, 5]
        orig = x[:, :5] / u.clip(1e-12)[:, None]
        after = y[:, :5] / v.clip(1e-12)[:, None]
        target = np.eye(6)[b["target"][task]]
        valid = test if task == "trade" else test & b["stable"]
        shared = b["shared"].any(1)
        for scope, m in (("all", valid), ("shared", valid & shared), ("trades_only", valid & (target[:, 5] == 0))):
            if scope == "trades_only":
                p, q, t = orig[m], after[m], target[m, :5]
            else:
                p, q, t = x[m], np.c_[after[m] * u[m, None], x[m, 5]], target[m]
            a = ((t - p) ** 2).sum(1)
            c = ((t - q) ** 2).sum(1)
            rows.append(
                dict(
                    task=task + "_swap",
                    split=s,
                    scope=scope,
                    n=m.sum(),
                    ref=base,
                    model=extra,
                    events=(target[m, 5] == 0).sum(),
                    base=a.mean(),
                    score=c.mean(),
                    gain=(a - c).mean(),
                    **stats(b["frame"].iloc[m], a - c),
                )
            )


def main():
    b = setup()
    x = designs(b)
    rows = []
    for s in SPLITS:
        test, bank = forecasts(b, s, x)
        metrics(b, s, test, bank, rows)
        report(b, test, bank, s, rows)
        swap(b, test, bank, s, rows)
        if s == "strict":
            cal(b, test, bank, rows)
            examples(b, bank, test)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "iolitecue.csv", index=False, float_format="%.10f")
    show = (tab.split == "strict") & (tab.scope == "all")
    print(
        tab.loc[show, ["task", "n", "events", "ref", "model", "base", "score", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        tab.loc[
            (tab.split == "strict") & tab.task.str.endswith("_call"),
            ["task", "model", "n", "events", "top", "forecast", "rate", "median", "delayed"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
