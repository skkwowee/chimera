"""Pyrolusite. Can preplant movements after the injury or buy context
change the round forecast beyond Columbite Half?

Exploratory development only. Reconstruct Half on every preplant +2s
clock. Transfer log-odds changes from paired win regressions trained on
eligible folds and integrated with the same 36 casualty-count forecasts.
All additional inputs come from the pause or earlier. Actual loss counts
over five seconds enter conditional training only. No held forecast
enters training. Strict excludes teams, event and map. Teams excludes
teams and event. Maps excludes map. First retains one eligible reading
per round. Paired 95% series intervals condition on fixed predictions,
omitting model selection and refit uncertainty. Clocks can overlap.

Respond compares movement, shooting, health damage and approach to
the midpoint of the original engagement with the reference. Budget adds
freeze purchases, money, prior score and changes in resources. Use a
single Newton update about the fitted Combined regression, penalty 900
on standardized new fields, accounting for the adjustment to the base
coefficients. Invert motion signs, shift movement among living allies
or use earlier movement as controls. The sign inversion can be learned
back by the fitted regression.

After inspecting several windows and residual associations, test a
fixed adjustment for players near the likely target site who have not
fired in three seconds and have no incoming clear rival line at the
current or previous quarter-second pose. Reserve sums their proximity,
T minus CT. Blend two directed site distances using T body strength and
C4 proximity as in Tantalite, then exponentiate minus distance divided
by 1,400. Add .2 times the result on Half's log odds. Focus multiplies
this adjustment by the absolute difference in the two site weights,
shrinking the change if T approach has no clear preferred site. The
weights indicate geometry and do not estimate known intent.

All_live counts everyone alive. No_guns drops the firing filter and
No_line drops the line filter. Partner cycles the quiet flag among
living allies. Short uses one second, Earlier uses the preceding three
seconds, Wrong_site reverses the site weights. Hidden instead
checks projected view in place of the incoming line test via eye to head or torso lines, smoke, flash
and a 50-degree cone sampled at six offsets (-192,-129,-96,-64,-32,0
ticks). Anonymous replaces shots with gunfire within 2,000 units or
a step within 550 units of a live rival at the latest sampled pose
through that event. These are spectator proxies for availability,
not perception. Shift alerts count the first crossing per round per
threshold and score the side gaining probability. This is an offline
review diagnostic, not an in-game recommendation.
"""

import time

import numpy as np
import pandas as pd
from aragonitebank16 import window
from columbitevalue16 import (
    IDS,
    OUT,
    SET,
    assess,
    designs,
    development,
    expit,
    gap,
    gather,
    groups,
    labels,
    ledger,
    logistic,
    logit,
    momentum,
    perturb,
    roster,
    rotate,
    sample,
    side,
    standard,
)
from ripplekit16 import travel

FILE = OUT / "pyrolusitevalue.csv"


def total(v):
    return gap(side(v))


def norm(v):
    return np.linalg.norm(v, axis=-1)


def paired(v):
    return v.reshape(len(v), 2, 5)


def earlier(z, d):
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        take = np.searchsorted(off, [-64, -1, 32, 64, 96, 128])
        np.testing.assert_array_equal(off[take], [-64, -1, 32, 64, 96, 128])
        i = z["ix"]
        np.testing.assert_array_equal(z["tick"], f["tick"][i] + 128)
        np.testing.assert_array_equal(z["r"], f["r"][i])
        frames = f["x"][i[:, None], take]
    np.testing.assert_array_equal(frames[:, -1], z["x"][:, 0])
    old = frames[:, 1]
    assert (old[:, :, 5][z["live"]] > 0).all()
    routes = []
    for j in (0, 1, 3):
        r, _ = travel(d, dict(r=z["r"], now=frames[:, j]))
        routes.append(r[..., 0])
    return frames, np.stack([*routes, z["dist"][:, 1], z["dist"][:, 0]], 1)


def burst(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    a, e = window(events, z["r"], z["tick"] - 192, 192)
    _, tick, i, j, gun, kind, hp = e.T
    elapsed = z["tick"][a] - tick
    assert (elapsed >= 0).all()
    fired = (kind == 2) & (gun == 1) & (i >= 0)
    hit = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 0) & (hp > 0) & (gun == 1)
    kill = (kind == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)

    def mat(mask, who=i, value=1):
        out = np.zeros_like(z["live"], dtype=float)
        np.add.at(out, (a[mask], who[mask]), value if np.isscalar(value) else value[mask])
        return out

    return dict(
        shots=mat(fired & (elapsed <= 128)),
        prior=mat(fired & (elapsed > 128)),
        hp=mat(hit, i, hp / 100),
        hurt=mat(hit, j, hp / 100),
        kills=mat(kill),
        lost=mat(kill, j),
    )


def action(z, frames, routes, body, events, key):
    live = z["live"]
    old = frames[:, 1]
    alive = old[:, :, 5] > 0
    now = frames[:, -1]
    hold = z["kit"][:, :, 0]
    recent = routes[:, -1]
    strength = body + 2 * hold
    if key == "swap":
        hold = np.take_along_axis(hold, rotate(live), axis=1)
        strength = body + 2 * hold
    weight = expit(2 * gap((np.exp(-recent[:, :, :5] / 825) * strength[:, None, :5]).sum(2)))
    if key == "other":
        weight = 1 - weight

    def aim(arr):
        return weight[:, None] * arr[:, 0] + (1 - weight[:, None]) * arr[:, 1]

    new = aim(recent)
    distance = aim(routes[:, 1])
    start = aim(routes[:, 0])
    middle = aim(routes[:, 2])
    approach = ((distance - new) / 400).clip(-1, 1)
    before = ((start - distance) / 210).clip(-1, 1)
    response = ((distance - middle) / 210).clip(-1, 1)
    end = ((middle - new) / 210).clip(-1, 1)
    if key == "shift":
        peer = rotate(live)
        approach, response, end = [np.take_along_axis(v, peer, axis=1) for v in [approach, response, end]]
    if key == "past":
        approach = before
        end = before
        response = before
    if key == "reverse":
        approach, response, end = -approach, -response, -end
    access = live * np.exp(-new / 900)
    initial = alive * np.exp(-distance / 900)
    run = approach * live
    enter = run.clip(0)
    away = -run.clip(max=0)
    shift = total(run * access)
    accel = total((end - response) * access)
    late = np.exp(-(115 - z["sec"]) / 18)
    killed = alive & ~live
    pace = gap(side(approach * access))
    carrier = (hold * run).sum(1)
    fast = (hold * access).sum(1)
    lose = side(initial * killed)
    # Players still more than 1,100 units from the current focus.
    scramble = (distance > 1100) * live
    changes = np.c_[
        side(run),
        shift,
        accel,
        total(enter * access),
        total(away * access),
        carrier,
        carrier * fast,
        side(run * scramble),
        total(run) * late,
        pace * late,
        gap(lose),
        total(killed),
    ]
    quiet = live & (events["shots"] == 0)
    active = live & ~quiet
    firing = np.log1p(events["shots"])
    hurt = events["hurt"]
    shot = np.c_[
        total(events["hp"] * live),
        total(hurt * live),
        total(events["kills"] * live),
        total(firing * live),
        total(run * quiet),
        total(run * active),
        total(run * events["hp"]),
        total(run * hurt),
        total(access * events["hp"]),
        total(access * quiet),
        total(access * firing),
        total(events["prior"] * live),
    ]
    # Closing distance to either endpoint of the original injury for responders.
    row = np.arange(len(old))
    shooter = old[row, z["i"], :3]
    victim = old[row, z["j"], :3]
    support = live.copy()
    support[row, z["i"]] = False
    support[row, z["j"]] = False
    base = (shooter + victim) / 2
    prev = norm(old[:, :, :3] - base[:, None])
    current = norm(now[:, :, :3] - base[:, None])
    last = norm(frames[:, 3, :, :3] - base[:, None])
    advance = ((prev - current) / 400).clip(-1, 1)
    if key == "shift":
        advance = np.take_along_axis(advance, rotate(live), axis=1)
    if key == "reverse":
        advance = -advance
    if key == "past":
        advance = ((norm(frames[:, 0, :, :3] - base[:, None]) - prev) / 210).clip(-1, 1)
    close = support * np.exp(-current / 700)
    assist = np.c_[
        total(advance * support),
        total(close * advance),
        total(advance * support * quiet),
        total(close),
        total(close * firing),
        total(close * hurt),
        total(close * events["hp"]),
        total((last - current) * close),
        total(advance * access),
        total(advance * run),
    ]
    return dict(advance=changes, shoot=shot, assist=assist, respond=np.c_[changes, shot, assist])


def budget(z, d, frame):
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[z["r"], 1]
    assert z["sec"].min() > 2
    value = freeze[:, :, 2] / 5000
    wallet = freeze[:, :, 3] / 5000
    main = freeze[:, :, 12:16].sum(2) > 0
    cheap = value < 0.4
    gun = z["kit"][:, :, 6:10].sum(2) > 0
    live = z["live"]
    lost = ~live
    buy = side(value) / 5
    small = side(cheap)
    poor = buy < 0.5
    size = side(live)
    short = np.exp(-(115 - z["sec"]) / 20)
    oldgun = main & live
    upgrade = gun & ~main
    value_now = z["x"][:, 0, :, 7] / 5000
    remains = side(wallet) / 5
    resources = np.c_[
        gap(buy),
        buy,
        gap(small),
        gap(paired(value).std(2)),
        total(main),
        gap(remains),
        gap(poor * 1.0),
        total((freeze[:, :, 1] == 0) & live),
        gap(buy) * gap(size) ** 2,
    ]
    move = np.c_[
        total(upgrade),
        total(oldgun & ~gun),
        total(lost * main),
        total(live * value),
        total((value_now - value) * live),
        total(wallet * live),
        total(lost * wallet),
        total(gun * (value < 0.5)),
        total(lost * value),
        total(cheap * live),
    ]
    all_rows = np.array([min(v) for v in d.groupby(["series", "demo", "round"]).indices.values()])
    f = d.iloc[all_rows]
    link = pd.Index(all_rows).get_indexer(z["r"])
    order = roster()[all_rows]
    team = np.where(order[:, 0] < 5, 1, -1)
    scores = np.zeros((len(f), 2))
    for _, ix in f.groupby(["series", "demo"]).indices.items():
        count = np.zeros(2)
        for h in ix[np.argsort(f["round"].to_numpy()[ix])]:
            first = 0 if team[h] == 1 else 1
            scores[h] = count[[first, 1 - first]]
            count[first if f.win.iat[h] else 1 - first] += 1
    scores = scores[link]
    rd = frame["round"].to_numpy()
    np.testing.assert_array_equal(scores.sum(1), rd - 1)
    point = (scores >= 12).astype(float)
    margin = gap(scores)
    pistol = np.isin(rd, [1, 13])
    last = np.isin(rd, [12, 24]) | ((rd > 24) & (rd % 3 == 0))
    rank = np.c_[
        margin,
        margin / (rd + 3),
        point,
        margin * gap(buy),
        pistol,
        last,
        (rd > 24),
        gap(point) * gap(size),
        gap(remains) * poor.any(1),
    ]
    preserve = np.c_[
        total(wallet * live) * short,
        total(value_now * live) * short,
        gap(poor * size),
        gap(remains * size),
        gap((1 - point) * size),
        gap((~last[:, None]) * buy * size),
        gap(buy) * (size.min(1) < 3),
        gap(buy) * short,
    ]
    return dict(buy=resources, recovered=move, score=rank, save=preserve, budget=np.c_[resources, move, rank, preserve])


def forecasts(z, x, count, extra, idx, f, cv, parts):
    y = z["win"]
    q = f[:, :36]
    observed = count[np.arange(len(x)), IDS[idx]]
    named = {k: np.zeros(len(x)) for k in parts}
    ref = np.zeros(len(x))
    for tr, te in zip(*cv, strict=True):
        u = standard(x, tr)
        u[:, 26:] *= 0.5
        u = np.c_[u, 0.45 * standard(extra, tr)[:, 1:]]
        known = np.c_[u[tr], observed[tr]]
        beta = logistic(known, y[tr], penalty=125)

        def price(coef, v=0, rows=u[te], grid=count[te], law=q[te]):
            return (expit((rows @ coef[:-5] + v)[:, None] + grid @ coef[-5:]) * law).sum(1)

        ref[te] = price(beta)
        fit = expit(known @ beta)
        w = fit * (1 - fit)
        H = known.T @ (w[:, None] * known) + np.eye(known.shape[1]) * 125
        H[0, 0] -= 125
        adj = np.linalg.solve(H, known.T * w)
        residual = y[tr] - fit
        for key, data in parts.items():
            new = standard(data, tr)[:, 1:]
            a = new[tr]
            R = adj @ a
            h = a.T @ (w[:, None] * (a - known @ R)) + np.eye(a.shape[1]) * 900
            adjust = np.linalg.solve(h, a.T @ residual)
            named[key][te] = price(beta - R @ adjust, new[te] @ adjust)
    return ref, named


def odds(p):
    return logit(p.clip(0.000001, 0.999999))


def compare(z, frame, s, f, idx, ref, new):
    p = f[:, 71]
    form = gather(OUT / "columbiteform-history-local.npz", z, s)["surviving"]
    prev, _, _ = ledger(z, frame, f, idx, roster())
    gear = 0.5 * (odds(ref) - odds(f[:, 72]))
    base = momentum(z, f, 64) + gear
    history = 2 * prev[:, 7] + 0.5 * (odds(form) - odds(p))
    half = perturb(p, base + history)
    if s == "strict":
        with np.load(OUT / "columbiteblend-win-local.npz") as g:
            np.testing.assert_array_equal(z["r"], g["r"])
            np.testing.assert_array_equal(z["tick"], g["tick"])
            np.testing.assert_allclose(half, g["half"], atol=1e-6, rtol=0)
    predicted = dict(half=half, joint=p, sum=perturb(p, base + 2 * history))
    for key, v in new.items():
        predicted[key] = perturb(half, odds(v) - odds(ref))
    return predicted


def markers(z, frame, past, routes, body):
    from competition16 import degrees
    from scoroditevalue16 import sight

    live = z["live"]
    kit = z["kit"]
    hold = kit[:, :, 0]
    now = routes[:, -1]
    p = expit(2 * gap((np.exp(-now[:, :, :5] / 825) * (body + 2 * hold)[:, None, :5]).sum(2)))
    dist = p[:, None] * now[:, 0] + (1 - p[:, None]) * now[:, 1]
    other = (1 - p[:, None]) * now[:, 0] + p[:, None] * now[:, 1]
    old = p[:, None] * routes[:, 1, 0] + (1 - p[:, None]) * routes[:, 1, 1]
    reach = np.exp(-dist / 1400) * live
    outer = np.exp(-other / 1400) * live
    sec = z["sec"]
    # Use the last sampled player positions no later than each event.
    offsets = np.array([192, 129, 96, 64, 32, 0])
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"] - 384, 384)
    _, tick, i, _, gun, kind, _ = e.T
    lag = z["tick"][a] - tick
    assert (lag >= 0).all() and (lag < 384).all()
    fire = (i >= 0) & (kind == 2) & (gun == 1)
    step = (i >= 0) & (kind == 3)

    def any_event(test):
        score = np.zeros_like(live)
        score[a[test], i[test]] = True
        return score

    fired = any_event(fire & (lag < 192))
    walking = any_event(step & (lag < 192))
    previous = any_event(fire & (lag >= 192))
    ok = np.flatnonzero((fire | step) & (lag < 192))
    t = a[ok]
    j = i[ok]
    loc = np.searchsorted(-offsets, -lag[ok], side="right") - 1
    assert (offsets[loc] >= lag[ok]).all()
    x = past[t, loc]
    diff = norm(x[np.arange(len(t)), j, None, :3] - x[:, :, :3])
    foe = (j[:, None] // 5 != np.arange(10) // 5) & (x[:, :, 5] > 0)
    near = np.where(foe, diff, 1.0e5).min(1)
    emitted = np.zeros_like(live)
    in_range = near <= np.where(fire[ok], 2000, 550)
    emitted[t[in_range], j[in_range]] = True
    poses = past.reshape(-1, 10, past.shape[-1])
    subset = frame.iloc[np.repeat(np.arange(len(frame)), len(offsets))].reset_index(drop=True)
    subset["seconds"] = (sec[:, None] - offsets / 64).ravel()
    view = sight(dict(cur=poses, live=poses[:, :, 5] > 0, frame=subset))
    front = view & (degrees(poses) < 50) & (poses[:, :, 14, None] <= 0)
    np.testing.assert_array_equal(view.reshape(len(live), len(offsets), 10, 10)[:, -1], z["seen"][:, 0])
    exposed = front.any(1).reshape(len(live), len(offsets), 10).any(1)
    open_line = z["seen"].any((1, 2))
    unmarked = ~(open_line | fired)
    peer = rotate(live)
    close = reach * unmarked
    approach = np.clip((old - dist) / 400, -1, 1)

    def shift(a):
        return np.take_along_axis(a, peer, axis=1)

    raw = dict(
        reserve=close,
        all_live=reach,
        no_guns=reach * (~open_line),
        no_line=reach * (~fired),
        revealed=reach * fired,
        partner=reach * shift(unmarked),
        earlier=reach * ~(previous | open_line),
        older=reach * ~(previous | open_line | fired),
        short=reach * ~(open_line | any_event(fire & (lag < 64))),
        inactive=close * (~walking),
        walking=close * walking,
        hidden=reach * ~(exposed | fired),
        anonymous=reach * ~(emitted | exposed),
        sight=reach * ~exposed,
        silent=reach * ~emitted,
        wrong_site=outer * unmarked,
        raw=live * unmarked,
        near=close * reach,
        move=close * (1 + 0.5 * approach),
        back=close * (1 - 0.5 * approach),
        away=close * (1 + 0.5 * shift(approach)),
        gun_swap=reach * ~(open_line | shift(fired)),
        spend=close * body,
        held=close * (1 - hold),
    )
    result = {k: total(v) for k, v in raw.items()}
    clear = np.abs(2 * p - 1)
    result.update(
        {
            ("focus" if name == "reserve" else "focus_" + name): clear * result[name]
            for name in (
                "reserve",
                "all_live",
                "no_guns",
                "no_line",
                "partner",
                "earlier",
                "move",
                "back",
                "wrong_site",
                "hidden",
                "anonymous",
                "gun_swap",
            )
        }
    )
    result.update(
        mild=0.5 * result["reserve"],
        discount=0.5 * result["focus"],
        balance=result["reserve"] - 0.5 * result["wrong_site"],
        soft=(result["reserve"] + result["focus"]) / 2,
    )
    return result, close, fired, open_line, dist, p


def audit(rows, z, frame, s, pred, close, fired, opened, dist, focus):
    from tidetail16 import intervals

    q = pred["focus"]
    old = pred["half"]
    y = z["win"]
    # One total vote per round. The count of pauses is a scoring weight only.
    _, r, n = np.unique(z["r"], return_inverse=True, return_counts=True)
    w = 1 / n[r]
    names = [
        "half",
        "sum",
        "reserve",
        "focus_all_live",
        "focus_partner",
        "focus_wrong_site",
        "focus_no_guns",
        "focus_earlier",
        "focus_move",
    ]
    new = (q - y) ** 2
    delta = np.column_stack([(pred[k] - y) ** 2 - new for k in names])
    stats = intervals(frame, w, delta)
    for j, key in enumerate(names):
        rows.append(
            dict(
                split=s,
                scope="round_weight",
                task="win",
                n=len(n),
                model="focus",
                ref=key,
                score=np.average(new, weights=w),
                base=np.average(new + delta[:, j], weights=w),
                gain=np.average(delta[:, j], weights=w),
                **{k: v[j] for k, v in stats.items()},
            )
        )
    even = gap(side(z["live"])) == 0
    blocked = ~opened.any(1)
    carry = z["kit"][:, :, 0].any(1)
    for tag, mask in [
        ("clear", ~blocked),
        ("both", blocked & even),
        ("other", ~(blocked & even)),
        ("carrier", carry),
        ("loose", ~carry),
    ]:
        book = {k: pred[k][mask] for k in names + ["focus"]}
        assess(rows, dict(r=z["r"][mask]), frame.iloc[np.flatnonzero(mask)], s, tag, y[mask], book, ["focus"])
    if s != "strict":
        return
    for cut in (0.025, 0.05, 0.075):
        ids = np.flatnonzero(abs(q - old) >= cut)
        ix = ids[np.unique(z["r"][ids], return_index=True)[1]]
        if not len(ix):
            continue
        lead = q[ix] > old[ix]
        hit = lead == y[ix]
        base = np.where(lead, old[ix], 1 - old[ix])
        price = np.where(lead, q[ix], 1 - q[ix])
        rows.append(
            dict(
                split=s,
                scope="shift",
                task="win",
                model="focus",
                ref="half",
                cut=cut,
                n=len(ix),
                rounds=len(n),
                forecast=price.mean(),
                prior=base.mean(),
                observed=hit.mean(),
                hits=hit.sum(),
                miss=(~hit).sum(),
                gain=((base - hit) ** 2 - (price - hit) ** 2).mean(),
            )
        )
        if cut == 0.05:
            for yes in (True, False):
                for change in (True, False):
                    keep = ix[(hit == yes) & (lead == change)]
                    if not len(keep):
                        continue
                    i = keep[np.argmax(abs(q[keep] - old[keep]))]
                    a = frame.iloc[i]
                    print(
                        "case",
                        a.pair,
                        a["map"],
                        a["round"],
                        z["tick"][i],
                        "T odds",
                        old[i],
                        q[i],
                        "won",
                        y[i],
                        "plant",
                        z["plant"][i] / 64,
                        "focus",
                        focus[i],
                        "carrier",
                        np.flatnonzero(z["kit"][i, :, 0]),
                        "live",
                        np.flatnonzero(z["live"][i]),
                        "quiet",
                        np.flatnonzero(close[i] > 0),
                        "fired",
                        np.flatnonzero(fired[i]),
                        "rays",
                        np.flatnonzero(opened[i]),
                        "routes",
                        dist[i][z["live"][i]].round(),
                        flush=True,
                    )


def main():
    start = time.monotonic()
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    idx, _ = labels(z)
    x, count, forms, body = designs(z, d)
    earlier_poses, routes = earlier(z, d)
    events = burst(z)
    args = (z, earlier_poses, routes, body, events)
    parts = budget(z, d, frame)
    parts.update(action(*args, "main"))
    for tag in ["other", "swap", "shift", "past", "reverse"]:
        parts[tag] = action(*args, tag)["respond"]
    parts["both"] = np.c_[parts["respond"], parts["budget"]]
    scores, close, fired, open_line, dist, focus = markers(z, frame, earlier_poses, routes, body)
    print("features", round(time.monotonic() - start, 1), flush=True)
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(SET, z, s)["joint"]
        ref, new = forecasts(z, x, count, forms["combined"][0], idx, f, cv, parts)
        pred = compare(z, frame, s, f, idx, ref, new)
        pred.update({k: perturb(pred["half"], 0.2 * v) for k, v in scores.items()})
        audit(rows, z, frame, s, pred, close, fired, open_line, dist, focus)
        print(
            s,
            round(time.monotonic() - start, 1),
            {
                k: round(float(((v - z["win"]) ** 2).mean()), 7)
                for k, v in pred.items()
                if k in ["half", "sum", "focus", "reserve", "respond", "budget"]
            },
            flush=True,
        )
        assess(rows, z, frame, s, "win", z["win"], pred, ["respond", "reserve", "focus"])
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
