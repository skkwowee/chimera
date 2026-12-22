"""Spodumene. Who breaks silence on the side hit by a flash?

Development replay only. Require a new flash report on at least one
opponent at each unique 5v5 pop. Other reports can overlap. Neither
team fires a gun from tick -64 through +32 inclusive. The +32 read is still preplant with
unchanged HP since the pop. All qualifying clocks stay in the denominator
irrespective of later fight, survival, other flashes or early round end.

Primary fixed before fitting. Identify the first player on the receiving
team to discharge a gun during ticks 33..128, or none (ties also none).
Compare strict summed six-state Brier for current vs frozen. Hold the
same current equipment, all flash markers, and current smoke fixed, vary
where the ten are and face. Frozen reuses detonation poses with matching
quarter-second motion history. It is a same-risk-set control, not a
forecast issued at detonation. Neither the opponent nor the target of
the first shot needs to be known. No inference about firing intent.

Other targets independently refit on all the same clocks. Late requires
at least one full second from the read to that first shot.
Hit requires the first shooter to damage some enemy by +128 with a gun, even if they
needed another bullet. Clean requires the same shooter to do this
before any enemy gun damage, and survive through +320 or round end.
Early firing that fails a requirement scores none. Opponents can fire
earlier. Lag in call tables is from the +32 read. Slot labels start at 1.

Markers rotates reports within team while retaining each player's
actual weapon proxy. Plain zeroes reports. Advance projects both
sides while Reverse reverses both. Mixed poses serve as descriptive
controls in the matched contrasts only.
Budget is a retrospective volume of 100 first calls, not a fixed threshold.
Alert uses a fixed threshold once per round. Interval columns in these
rows describe empirical rate minus mean score. Half and second columns
count correct calls with at least that lead. Mixed controls can break wall
geometry and are diagnostics. Predicted swings shift positions forward .5s at clipped recent horizontal velocity,
stopping at the current position when blocked. All rays use static world
geometry. The smoke approximation holds the active ellipsoids fixed.
A demo flash marker is neither a screen measure nor a countdown.
Paired intervals resample series with held forecasts fixed. Strict removes
same event, either team and map. Teams removes same teams and event.
Maps only removes the held map. Matched contrasts use descriptive
overlap weights and do not establish a reaction to seeing a flash.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from dioptasecue16 import strata
from exactbridge16 import partners
from fusehunt16 import fit
from garnetcue16 import stats
from history16 import OUT, development
from onyxcue16 import alerts
from peonycue16 import slot
from poprisk16 import deaths
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

TASKS = ["fire", "late", "hit", "clean"]


def data():
    d = development()[0]
    with np.load(OUT / "popgrid-local.npz") as g, np.load(OUT / "popfire-targets-local.npz") as e:
        r, t, w, x = g["r"], g["tick"], g["who"], g["x"][:, :7]
        for k in ("r", "tick", "who"):
            np.testing.assert_array_equal(e[k], g[k])
        np.testing.assert_array_equal(g["offsets"][:7], [-64, -32, -16, -1, 0, 16, 32])
        opp = np.arange(10) // 5 != w[:, None] // 5
        fresh = opp & (x[:, 3, :, 14] == 0) & (x[:, 4, :, 14] > 0)
        keep = fresh.any(1) & (e["prior"][:, :, 0].sum(1) == 0) & (e["emit"][:, :, 0].min(1) > 32)
        keep &= (
            (x[:, 4, :, 5] == x[:, 6, :, 5]).all(1)
            & (x[:, 6, :, 13] == 0).all(1)
            & g["present"][:, [2, 4, 5, 6]].all((1, 2))
        )
        raw = np.load(OUT / "popfire-local.npz")["events"]
        key, tick, _, _, gun, kind, _ = raw.T
        shots = (kind == 2) & (gun == 1)
        ss = np.sort(key[shots].astype(np.int64) * 10**7 + tick[shots])
        z = r.astype(np.int64) * 10**7 + t
        keep &= np.searchsorted(ss, z - 64) == np.searchsorted(ss, z + 33)
        clock = g["clock"][keep]
        r, t, w, x, fresh, opp = [v[keep] for v in (r, t, w, x, fresh, opp)]
        emit = e["emit"][keep, :, 0]
        when = e["when"][keep]
        prior = e["prior"][keep]
    frame = d.iloc[r].reset_index(drop=True).assign(seconds=clock + 0.5)
    a = np.arange(len(r))
    i = 5 * (1 - w[:, None] // 5) + np.arange(5)
    j = 5 * (w[:, None] // 5) + np.arange(5)

    def own(m):
        return m[a[:, None], i]

    death = own(deaths(r, t))
    shot = own(emit)
    delay = shot.min(1)
    first = (shot == delay[:, None]) & (shot <= 128)
    first &= first.sum(1)[:, None] == 1
    dealt = own(when.min(2))
    incoming = own(when.min(1))
    assert (dealt >= shot).all()
    hit = first & (dealt <= 128)
    clean = hit & (dealt < incoming.min(1)[:, None]) & (death > 320)
    target = np.stack([first, first & (shot >= 96), hit, clean], axis=2)
    print("sample", len(r), len(np.unique(r)), target.sum((0, 1)), flush=True)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = frame["map"].to_numpy()[ix]
    plans = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != nm, arena == nm) for nm in np.unique(arena)],
    )
    return dict(
        frame=frame,
        group=group,
        plans=plans,
        r=r,
        tick=t,
        who=w,
        x=x,
        fresh=fresh,
        opp=opp,
        a=a,
        i=i,
        j=j,
        delay=delay,
        death=death,
        shot=shot,
        dealt=dealt,
        incoming=incoming,
        when=when,
        y=target,
        prior=prior,
        win=frame.win.to_numpy(bool) == (w >= 5),
    )


def poses(z):
    x, opp = z["x"], z["opp"]
    old, mid, now = x[:, 4], x[:, 5], x[:, 6]

    def step(k, l):
        speed = x[:, k, :, :2] - x[:, l, :, :2]
        return speed * np.minimum(1, 62.5 / np.linalg.norm(speed, axis=2).clip(min=1))[:, :, None]

    before, half, motion = step(4, 2), step(5, 4), step(6, 5)
    home = opp[:, :, None]
    fixedyaw = now.copy()
    fixedyaw[:, :, 3:5] = old[:, :, 3:5]
    other = now.copy()
    other[:, :, 3:5] = now[:, np.arange(10) // 5 * 5 + (np.arange(10) + 1) % 5, 3:5]
    field = dict(
        frozen=(old, before),
        half=(mid, half),
        current=(now, motion),
        receiver=(np.where(home, now, old), np.where(home, motion, before)),
        attacker=(np.where(home, old, now), np.where(home, before, motion)),
        facing=(fixedyaw, motion),
        wrong=(other, motion),
    )
    return field


def produce(z):
    frame = z["frame"]
    smoke = clouds(frame)
    fields = poses(z)
    n = len(frame)
    sight = {k: np.zeros((n, 10, 10), bool) for k in fields}
    now, motion = fields["current"]
    for name, move in [("advance", motion), ("reverse", -motion)]:
        fields[name] = (now.copy(), move)
        sight[name] = np.zeros((n, 10, 10), bool)
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, b = np.where(np.arange(10)[:, None] // 5 != np.arange(10) // 5)
        r = np.repeat(ix, len(a))
        i, j = np.tile(a, len(ix)), np.tile(b, len(ix))
        for k, (p, shift) in fields.items():
            if k in ("wrong", "facing"):
                sight[k][ix] = sight["current"][ix]
                continue
            if k in ("advance", "reverse"):
                origin = p[ix, :, :3].copy()
                origin[:, :, 2] += 45 - 14 * p[ix, :, 11]
                end = origin.copy()
                end[:, :, :2] += 2 * shift[ix]
                free = clear(scene, origin.reshape(-1, 3), end.reshape(-1, 3)).reshape(-1, 10)
                p[ix, :, :2] += 2 * shift[ix] * free[:, :, None]
            eye = p[r, i, :3].copy()
            eye[:, 2] += 64 - 18 * p[r, i, 11]
            torso = p[r, j, :3].copy()
            torso[:, 2] += 45 - 14 * p[r, j, 11]
            head = p[r, j, :3].copy()
            head[:, 2] += 64 - 18 * p[r, j, 11]
            sight[k][r, i, j] = (clear(scene, eye, torso) | clear(scene, eye, head)) & ~obscured(smoke, r, eye, torso)
        del scene, mesh, tri
    return fields, sight


def features(z):
    fields, light = produce(z)
    a, i, j, x, prior = (z[k] for k in ["a", "i", "j", "x", "prior"])
    fresh = z["fresh"]

    def own(v):
        return v[a[:, None], i]

    def rival(v):
        return v[a[:, None], j]

    def pair(v):
        return v[a[:, None, None], i[:, :, None], j[:, None, :]]

    def layer(*args):
        return np.stack(np.broadcast_arrays(*args), 2)

    def join(*args):
        return np.concatenate(args, 2)

    now = x[:, 6]
    load = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    ready = load * (now[:, :, 14] == 0)
    oldf = x[:, 4, :, 14]
    newf = x[:, 6, :, 14]
    friendly = own(now)
    state = layer(
        i < 5,
        z["frame"].seconds.to_numpy()[:, None] / 90,
        friendly[:, :, 5] / 100,
        friendly[:, :, 7] / 5000,
        own(load),
        friendly[:, :, 10],
        friendly[:, :, 11],
        own(prior[:, :, 1]).clip(max=5) / 5,
        rival(now[:, :, 7]).mean(1)[:, None] / 5000,
    )
    report = layer(
        own(oldf),
        own(fresh),
        own(newf),
        own(newf) > 0,
        own(ready),
        own(newf).mean(1)[:, None],
        rival(newf).mean(1)[:, None],
    )
    status = join(state, report)
    metrics = {}

    def make(k):
        p, m = fields[k]
        angle = degrees(p)
        ownline = pair(light[k])
        enemyline = pair(light[k].transpose(0, 2, 1))
        away = rival(p[:, :, :3])[:, None] - own(p[:, :, :3])[:, :, None]
        dist = np.linalg.norm(away, axis=3)
        near = np.exp(-dist / 750)
        foe = pair(angle.transpose(0, 2, 1))
        aim = pair(angle)
        dot = np.exp(-aim / 18)
        rev = np.exp(-foe / 18)
        source = own(m)
        target = rival(m)
        inc = (away[:, :, :, :2] * source[:, :, None]).sum(3) / dist.clip(min=1)
        rush = -(away[:, :, :, :2] * target[:, None]).sum(3) / dist.clip(min=1)
        mine = ownline * dot
        pressure = enemyline * rev
        metrics[k] = (ownline, enemyline, dist, aim, foe, inc, rush, mine, pressure)
        return layer(
            near.max(2),
            near.sum(2),
            ownline.sum(2),
            enemyline.sum(2),
            mine.max(2),
            pressure.max(2),
            dot.max(2),
            rev.max(2),
            (near * dot).max(2),
            (near * rev).max(2),
            (near * ownline).max(2),
            np.linalg.norm(source, axis=2) / 60,
            (inc * near).max(2) / 60,
            (rush * near).max(2) / 60,
            (rush * dot * near).max(2) / 60,
            ((inc + rush) * dot * near).max(2) / 60,
            ((inc + rush) * rev * near).max(2) / 60,
        )

    geo = {k: make(k) for k in fields}
    z["geo"] = metrics

    def joint(k, report_now=newf):
        ready = load * (report_now == 0)
        ownline, enemyline, dist, aim, foe, inc, rush, mine, pressure = metrics[k]
        mobile = mine * own(ready)[:, :, None]
        aimed = pressure * rival(ready)[:, None, :]
        challenge = (aimed * mobile).max(2)
        return layer(
            mobile.max(2),
            aimed.max(2),
            challenge,
            (aimed * own(report_now)[:, :, None]).max(2),
            (mobile * rival(report_now)[:, None]).max(2),
        )

    models = {
        k: join(status, geo[k], joint(k))
        for k in ("frozen", "current", "receiver", "attacker", "half", "wrong", "facing")
    }
    models["plain"] = join(state, geo["current"], joint("current", np.zeros_like(newf)))
    peer = np.arange(10) // 5 * 5 + (np.arange(10) + 1) % 5
    wrong_report = newf[:, peer]
    swapped = layer(
        own(oldf[:, peer]),
        own(fresh[:, peer]),
        own(wrong_report),
        own(wrong_report) > 0,
        own(load * (wrong_report == 0)),
        own(newf).mean(1)[:, None],
        rival(newf).mean(1)[:, None],
    )
    models["markers"] = join(state, geo["current"], swapped, joint("current", wrong_report))
    past = layer(
        own(oldf),
        own(fresh),
        own(oldf) > 0,
        own(load * (oldf == 0)),
        own(oldf).mean(1)[:, None],
        rival(oldf).mean(1)[:, None],
    )
    models["flags"] = join(state, geo["current"], past, joint("current", oldf))
    for k in ("advance", "reverse"):
        extra = geo[k][:, :, [0, 2, 3, 4, 5, 8, 9]]
        models[k] = join(models["current"], extra)

    def paired(k):
        line, enemyline, dist, aim, foe, inc, rush, mine, pressure = metrics[k]
        _, _, dist0, aim0, foe0, _, _, mine0, pressure0 = metrics["frozen"]
        danger = np.exp(-foe / 18) * np.exp(-dist / 750)
        active = pressure * rival(ready)[:, None, :]
        own_motion = mine - mine0
        other_motion = pressure - pressure0
        near = np.exp(-dist / 750)
        mutual = mine * active
        ready_mate = mine * own(ready)[:, :, None]
        burden = active * (own(oldf)[:, :, None] > 1.1)
        others = ~np.eye(5, dtype=bool)[None, :, :, None]

        def help(v):
            return (v[:, None] * others).max(2)

        shared = help(burden)
        both = help(ready_mate)
        return layer(
            (near * np.exp(-aim / 18) - np.exp(-dist0 / 750 - aim0 / 18)).max(2),
            (danger - np.exp(-dist0 / 750 - foe0 / 18)).max(2),
            own_motion.max(2),
            other_motion.max(2),
            mutual.max(2),
            (mine * shared).max(2),
            (near * shared).max(2),
            (mine * both).max(2),
            (near * both).max(2),
            (danger * shared).max(2),
            (active * (1 - both)).max(2),
        )

    turn = paired("current")
    models["link"] = join(models["current"], turn)
    models["other"] = join(models["current"], np.roll(turn, 1, axis=1))
    return models


def fits(z, models):
    y = z["y"]
    group = z["group"]
    n = len(group)
    rows = np.repeat(np.arange(n), 5)
    targets = y.reshape(-1, len(TASKS))
    bank = {}
    for split, plans in z["plans"].items():
        methods = (
            {k: v for k, v in models.items() if k in ("current", "frozen", "advance", "markers", "reverse", "plain")}
            if split == "strict"
            else {k: models[k] for k in ("current", "frozen", "advance")}
        )
        store = {}
        for key, x in methods.items():
            pred = np.zeros(y.shape, float)
            design = x.reshape(-1, x.shape[-1])
            assert np.isfinite(design).all()
            for train, test in plans:
                tr, te = train[group], test[group]
                assert not np.any(tr & te) and not pred[te].any()
                pred[te] = fit(design, targets, rows, tr, te).reshape(-1, 5, len(TASKS))
            assert (pred > 0).all() and (pred.sum(1) < 1).all()
            store[key] = pred
        bank[split] = store
        print(split, "done", flush=True)
    return bank


def evaluation(z, bank):
    y = z["y"]
    first = np.r_[True, np.diff(z["r"]) != 0]
    assert first.sum() == len(np.unique(z["r"]))
    frame = z["frame"]
    rows = []
    current, frozen = z["geo"]["current"], z["geo"]["frozen"]
    opened = (current[0] & ~frozen[0]).any((1, 2))
    dark = ~(frozen[0] | frozen[1]).any((1, 2))
    severity = z["x"][:, 4, :, 14] * z["fresh"]
    strong = severity.max(1) > 1.1
    tests = dict(all=np.ones(len(first), bool), first=first, new=opened, dark=dark, strong=strong)

    def err(prob):
        return np.square(y - prob).sum(1) + np.square(y.sum(1) - prob.sum(1))

    for split, store in bank.items():
        loss = {k: err(p) for k, p in store.items()}
        for main, ref in [
            ("current", "frozen"),
            ("current", "half"),
            ("current", "attacker"),
            ("current", "receiver"),
            ("receiver", "frozen"),
            ("attacker", "frozen"),
            ("current", "facing"),
            ("current", "wrong"),
            ("current", "plain"),
            ("current", "markers"),
            ("current", "flags"),
            ("advance", "current"),
            ("advance", "frozen"),
            ("advance", "step_in"),
            ("advance", "step_out"),
            ("advance", "reverse"),
            ("advance", "borrow"),
            ("link", "current"),
            ("link", "other"),
        ]:
            if ref not in store or main not in store:
                continue
            for subset, ix in tests.items():
                if subset != "all" and not (main == "current" and ref == "frozen"):
                    continue
                for j, task in enumerate(TASKS):
                    p = store[main][ix, :, j]
                    q = store[ref][ix, :, j]
                    t = y[ix, :, j]
                    delta = loss[ref][ix, j] - loss[main][ix, j]
                    count = t.any(1)
                    top = p.argmax(1)
                    prev = q.argmax(1)
                    active = np.flatnonzero(count)
                    role_p = p / p.sum(1)[:, None]
                    role_q = q / q.sum(1)[:, None]
                    role = (np.square(role_q - t) - np.square(role_p - t)).sum(1)
                    rows.append(
                        dict(
                            split=split,
                            test=task,
                            model=main,
                            ref=ref,
                            subset=subset,
                            n=ix.sum(),
                            events=count.sum(),
                            rate=count.mean(),
                            expected=p.sum(1).mean(),
                            err=loss[main][ix, j].mean(),
                            prev=loss[ref][ix, j].mean(),
                            gain=delta.mean(),
                            named=t[active, top[active]].sum(),
                            prior_named=t[active, prev[active]].sum(),
                            role_gain=role[count].mean(),
                            **stats(frame[ix], delta),
                        )
                    )
                    if subset == "all" and task == "fire" and main == "current" and ref == "frozen":
                        ext = stats(frame.iloc[active], role[count])
                        rows.append(
                            dict(
                                split=split,
                                test="conditional",
                                model=main,
                                ref=ref,
                                subset="active",
                                n=len(active),
                                rate=t[active, top[active]].mean(),
                                expected=role_p[active, top[active]].mean(),
                                gain=role[count].mean(),
                                **ext,
                            )
                        )
    return rows


def example(z, k, i, tag, p, old):
    j = z["i"][k, i]
    at = z["frame"].iloc[k]
    enemy = z["when"][k, j].argmin()
    fired = z["shot"][k, i] < 129
    actual = np.flatnonzero(z["y"][k, :, 0])
    print(
        tag,
        at.demo,
        at["round"],
        "r,tick",
        z["r"][k],
        z["tick"][k],
        "pop",
        slot(z["who"][k]),
        "call",
        slot(j),
        "p",
        round(p[k, i], 4),
        "current",
        round(old[k, i], 4),
        "first",
        slot(z["i"][k, actual[0]]) if len(actual) else "none",
        "timing",
        z["delay"][k],
        "shot",
        z["shot"][k, i] if fired else None,
        "enemy",
        slot(enemy) if z["dealt"][k, i] < 129 else None,
        "dmg",
        z["dealt"][k, i],
        "die",
        z["death"][k, i],
        "flags",
        np.round(z["x"][k, 4, z["i"][k], 14], 2),
        "won",
        z["win"][k],
    )
    for key in ("frozen", "current", "advance"):
        m = z["geo"][key]
        print(
            key,
            "aim",
            np.rint(m[3][k, i]),
            "line",
            m[0][k, i].astype(int),
            "pressure",
            np.rint(m[4][k, i]),
            "incoming",
            m[1][k, i].astype(int),
        )


def calls(z, store):
    q = z["a"]
    y = z["y"]
    frame = z["frame"]
    fresh = z["fresh"][q[:, None], z["i"]]
    rows = []
    for name in ("current", "frozen", "advance"):
        for j, task in enumerate(TASKS):
            p = store[name][:, :, j]
            score = p.max(1)
            top = p.argmax(1)
            hit = y[q, top, j]
            for volume in (None, 100):
                thresholds = [0.2, 0.35, 0.5] if not volume else [0]
                if volume:
                    mx = np.zeros(z["r"].max() + 1)
                    np.maximum.at(mx, z["r"], score)
                    thresholds = [np.partition(mx, -volume)[-volume]]
                for level in thresholds:
                    ix = alerts(z, 0, score >= level, score)
                    if len(ix) < 8:
                        continue
                    sel = top[ix]
                    ok = hit[ix]
                    good = ix[ok]
                    seen = score[ix]
                    count = len(ix)
                    shot = z["delay"][good] - 32
                    wrong = ~ok & y[ix, :, j].any(1)
                    row = dict(
                        split="strict",
                        test=task,
                        model=name,
                        subset="budget" if volume else "alert",
                        n=count,
                        events=len(good),
                        rate=ok.mean(),
                        expected=seen.mean(),
                        level=level,
                        wrong=wrong.sum(),
                        lost=(z["death"][ix, sel] <= 320).sum(),
                        won=z["win"][ix].sum(),
                        none=count - len(good) - wrong.sum(),
                        half=(shot >= 32).sum(),
                        second=(shot >= 64).sum(),
                        unmarked=(~fresh[good, top[good]]).sum(),
                        damage=y[ix, sel, 2].sum(),
                        safe=y[ix, sel, 3].sum(),
                        lead=np.median(shot) / 64 if len(shot) else np.nan,
                        **stats(frame.iloc[ix], ok - seen),
                    )
                    rows.append(row)
                    if name == "advance" and task == "fire" and volume:
                        old = store["current"][:, :, j]
                        ix = ix[np.argsort(-(p[ix, sel] - old[ix, sel]))]
                        masks = {
                            "hit": y[q, top, 3],
                            "ally": y[q, top, 3] & ~fresh[q, top],
                            "later": y[q, top, 2] & y[q, top, 1],
                            "miss": ~hit,
                            "no_damage": hit & ~y[q, top, 2],
                        }
                        for tag, cond in masks.items():
                            for k in ix[cond[ix]][:2]:
                                example(z, k, top[k], tag, p, old)
    return rows


def matched(z, b):
    # Choose a threat once for each receiver at the pop. Hold the target
    # identity and deadline fixed. No future event enters this ranking.
    frozen = z["geo"]["frozen"]
    current = z["geo"]["current"]
    foe = z["geo"]["attacker"]
    guard = z["geo"]["receiver"]
    line, _, dist, aim, rev, *_ = frozen
    rank = np.exp(-dist / 700) * (1 + 0.5 * np.exp(-aim / 25) + 0.5 * np.exp(-rev / 25))
    a = np.repeat(z["a"], 5)
    ix = np.tile(np.arange(5), len(z["a"]))
    i = z["i"][a, ix]
    jx = rank[a, ix].argmax(1)
    j = z["j"][a, jx]
    k = (a, ix, jx)
    ready = (z["x"][a, 4, i, 8] > 0) & (z["x"][a, 4, i, 9] == 0)
    close = dist[k] < 1200
    blind = z["x"][a, 4, i, 14] > 1.1
    old = aim[k]
    rival = rev[k]
    # Freeze both positions before evaluating the change of aim by
    # the potential responder. Movement alone cannot change this test.
    virtual = z["x"][:, 4].copy()
    virtual[:, :, 3:5] = z["x"][:, 6, :, 3:5]
    correct = old - degrees(virtual)[a, i, j]
    turned = correct >= 15
    current_hit = z["when"][a, i, j] < 129
    earlier_hit = z["when"][a, i, j] < z["when"][a, j, i]
    fired = z["y"][a, ix, 0]
    sidefeed = z["shot"][a, ix] < 129
    group = dict(frame=z["frame"].iloc[a].reset_index(drop=True))
    tasks = dict(
        fire=fired,
        personal=sidefeed,
        hit=fired & current_hit,
        beat=earlier_hit,
        enemy=z["when"][a, j, i] < 129,
        die=z["death"][a, ix] <= 320,
        clean=z["y"][a, ix, 3],
        residual=fired - b["current"][a, ix, 0],
        old_residual=fired - b["frozen"][a, ix, 0],
    )
    baseline = np.c_[np.digitize(dist[k], [350, 650, 900]), old // 30, rival < 25, blind]
    free = (~line[k]) & close & ready & (old < 90)
    rows = []
    for tag, m, v, cell in [
        ("appears", free, current[0][k], baseline),
        ("only_foe", free & ~guard[0][k], foe[0][k], baseline),
        ("only_home", free & ~foe[0][k], guard[0][k], baseline),
        ("turn", close & ready & (old >= 20) & (old < 100), turned, np.c_[baseline, line[k]]),
        (
            "hidden",
            close & ready & (old >= 20) & (old < 100) & ~line[k] & ~current[0][k],
            turned,
            np.c_[baseline, foe[0][k]],
        ),
        (
            "flash_current",
            close & ready & (old < 90) & (z["x"][a, 3, i, 14] == 0),
            blind,
            np.c_[baseline[:, :3], line[k], current[0][k], turned],
        ),
        ("flash", close & ready & (old < 90) & (z["x"][a, 3, i, 14] == 0), blind, np.c_[baseline[:, :3], line[k]]),
        ("entry", free, foe[0][k], np.c_[baseline, guard[0][k], turned]),
    ]:
        r = np.flatnonzero(m)
        if not v[r].any():
            continue
        rows.extend(strata(group, r, cell[r], tasks, [(tag, v)]))
    return rows


def main():
    z = data()
    models = features(z)
    bank = fits(z, models)
    table = pd.DataFrame(evaluation(z, bank) + calls(z, bank["strict"]) + matched(z, bank["strict"]))
    table.to_csv(OUT / "spodumenecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            (table.test == "fire") & (table.subset == "all") & (table.split == "strict"),
            ["test", "model", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
