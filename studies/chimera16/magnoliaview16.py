"""Magnolia. Does a teammate death leave time for a durable reply?

Development-only Cedar landmark, first 8-tick frame strictly after a
teammate dies to opposing gunfire within 56 ticks of an isolated preplant
injury, killer alive on the public feed, round active and helper alive.
Score all available helpers, never condition on a later exchange or survival.
No opposing position or identity, even visible, enters a player forecast.
Use shared friendly telemetry, public roster, map routes and anonymous pulse
proxies. These measure proximity to a demo event, not actual perception.

Primary: a named helper kills the killer by firearm 64..192 ticks after
the decision and survives the next 128 ticks or round end. Compare added
movement, projected access, ally activity and acoustic information against
own status, activity, roster and geometry. A three-second response here is
a study definition. Also audit the narrower original two-second trade,
no early personal gunfire/damage and two full seconds of follow-up.
Death, inactivity and round ends without a qualifying event are negatives.
Classic also requires a trade within two seconds of death. Clean requires
no helper gunfire or opposing gun HP in either direction before tick 64.
Duel means such a firearm exchange with the killer or a trade by tick 192.
Shot is personal discharge through 128. Convert is durable and round won.
Multiple prior deaths can share outcomes. First calls flag the first
qualifying clock in each round, then highest score. Only 'possible' ranks
retrospectively restrict to realized events. Brier gains are paired,
with intervals from fixed-score series resampling. Splits overlap.

Base includes equipment, own health and activity, public counts, friendly
resources and the last known teammate marker. Nav adds directed paths.
Full adds 8-tick motion, projected static rays to the teammate marker
linearly continued 8,16,32 ticks, team activity, and anonymous reports
from Cedar. Step within 1100 or gunfire within 2000 units, excluding
self and suppressing same-type bins with a friendly source. Older uses
the third-most-recent 8 ticks. Swap uses the next living teammate, or
self if alone. Pool uses team totals. Static removes motion and projected
paths. No location of the opposing killer guides these estimates.

Ridge primary and controls hold out event, both teams and map. Additional
logistic fits and trade decompositions are exploratory. Compact products
estimate exposure then multiply by Base's conditional prediction among
exposed training cases, with no future exposure required in test data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from cedarview16 import cohort, cues, events
from cedarviewlink16 import conditional
from dahliaview16 import forecast, norm
from foxgloveview16 import matrix
from history16 import OUT, development
from pairpaths16 import graph
from refugegrid16 import read
from rotateroute16 import bootstrap
from scipy.sparse.csgraph import dijkstra
from zephyrview16 import angle, eye, gaze


def prepare(d):
    z = read()
    ev, fall, killer, gun = events(d, z)
    g, a, i, x, offsets = cohort(z, ev, fall, killer, gun)
    assert (OUT / "cedarview-cues-local.npz").exists()
    shots, heard, fire, hit = cues(z, g, ev)
    with np.load(OUT / "cedarview-ray-local.npz") as f:
        np.testing.assert_array_equal(f["e"], g["e"][a])
        np.testing.assert_array_equal(f["i"], i)
        # Access to the last sampled friendly eye/body only, never its target.
        line = f["lines"][:, :, 0]
    t = {k: b[a] for k, b in g.items()}
    t.update(a=a, i=i, line=line)
    r, j, clock = t["r"], t["j"], t["clock"]
    # Retrospective labels only.
    k = killer[r, j]
    when = fall[r, k]
    lag = when - clock
    end = t["tick"] + z["remaining"][t["e"]]
    own = fall[r, i]
    assert np.all(lag > 0)
    trade = (killer[r, k] == i) & gun[r, k] & (lag <= 192) & (own > when)
    assert np.all(when[trade] <= end[trade])
    live = trade & (own > when + 128)
    later = trade & (lag >= 64)
    target = later & live
    left, right = np.searchsorted(ev[:, 0], [g["r"], g["r"] + 1])
    hurt = np.full((len(left), 10), 999)
    outgoing = hurt.copy()
    link = hurt.copy()
    for h, (l, b) in enumerate(zip(left, right, strict=True)):
        _, tick, src, dst, weap, kind, hp = ev[l:b].T
        dt = tick - g["clock"][h]
        use = (kind == 0) & (hp > 0) & (weap == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (dt > 0)
        np.minimum.at(hurt[h], dst[use], dt[use])
        np.minimum.at(outgoing[h], src[use], dt[use])
        foe = killer[g["r"][h], g["j"][h]]
        for other, helper in [(src, dst), (dst, src)]:
            linked = use & (other == foe)
            np.minimum.at(link[h], helper[linked], dt[linked])
    contact = np.minimum(hurt[a, i], outgoing[a, i])
    np.testing.assert_array_equal(outgoing[a, i] <= 128, hit[a, i] <= 128)
    clean = (fire[a, i] >= 64) & (contact >= 64)
    won = d.win.to_numpy()[r] == (i < 5)
    y = dict(
        durable=target,
        classic=target & (when <= t["death"] + 128),
        clean=target & clean,
        observed=target & (end >= when + 128),
        late=later,
        any_trade=trade,
        early=trade & ~later,
        punished=later & ~live,
        convert=target & won,
        win=won,
        shot=fire[a, i] <= 128,
    )
    y.update(
        available=(lag >= 64) & (own >= clock + 64) & (end >= clock + 64),
        duel=(link[a, i] <= 192) | trade,
        contact=(contact <= 192) | trade,
    )
    for key in ("available", "duel", "contact", "any_trade", "late"):
        assert y[key][target].all()
    delay = np.minimum(link[a, i], np.where(trade, lag, 999))
    np.testing.assert_array_equal(delay <= 192, y["duel"])
    y.update(
        early_duel=delay < 64,
        late_duel=(delay >= 64) & (delay <= 192),
        clean_duel=clean & (delay <= 192),
        late_shot=(fire[a, i] >= 64) & (fire[a, i] <= 128),
    )
    t.update(delay=delay, wait=np.where(trade, lag, 999), contact=contact, fire=fire[a, i], rest=end - clock)
    return t, x, shots, heard, y


def routes(d, r, now, marker):
    """Directed navigation to last friendly position, straight fallback."""
    direct = norm(now - marker)
    out = direct.copy()
    graph_ok = np.zeros(len(r), bool)
    for arena, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{arena}.json")
        b, s = tree.query(now[ix])
        c, f = tree.query(marker[ix])
        roots, group = np.unique(f, return_inverse=True)
        for offset in range(0, len(roots), 96):
            take = (group >= offset) & (group < offset + 96)
            dist = dijkstra(adj.T, indices=roots[offset : offset + 96])[group[take] - offset, s[take]]
            ok = (b[take] < 180) & (c[take] < 180) & np.isfinite(dist)
            graph_ok[ix[take]] = ok
            where = ix[take][ok]
            out[where] = np.maximum(dist[ok], direct[where])
    return out, graph_ok


def design(d, t, x, shots, heard):
    a, i, j = t["a"], t["i"], t["j"]
    p, prev, old = x[a, 2, i], x[a, 1, i], x[a, 0, i]
    marker = x[a, 3, j]
    live = x[:, 2, :, 5] > 0
    allies = np.bincount(a)[a]
    opp = live.sum(1)[a] - allies
    assert (allies >= 1).all() and (opp >= 1).all()
    idx = np.arange(len(a))
    peer = np.where(np.roll(a, -1) == a, idx + 1, np.searchsorted(a, a))
    assert (a[peer] == a).all()

    def pool(z):
        return np.bincount(a, z)[a]

    gap = norm(p[:, :3] - marker[:, :3])
    route, ok = routes(d, t["r"], p[:, :3], marker[:, :3])
    near = np.exp(-gap / 400)
    ready = (p[:, 8] > 0) & (p[:, 9] == 0) & (p[:, 14] <= 0)
    active = shots[a, i].sum(1) > 0
    recent = shots[a, i, 0] > 0
    own = p[:, 5] / 100
    flash = p[:, 14] > 0
    hit = prev[:, 5] > p[:, 5]
    angle0 = angle(gaze(p), eye(marker) - eye(p))
    aim = np.cos(np.deg2rad(angle0))
    line = t["line"]
    open0 = line[:, 0]
    t.update(
        gap=gap,
        route=route,
        near=near,
        ok=ok,
        active=active,
        ready=ready,
        allies=allies,
        open=open0,
        steps=heard[a, i, 0, 0],
        guns=heard[a, i, 1, 0],
    )
    base = np.c_[
        np.ones(len(i)),
        i < 5,
        allies,
        opp,
        opp == 1,
        p[:, 13],
        (t["clock"] - t["death"]) / 8,
        t["age"] / 64,
        own,
        p[:, 6] / 100,
        p[:, 7] / 5000,
        p[:, 8].clip(0, 30) / 30,
        p[:, 9:12],
        ready,
        flash,
        hit,
        old[:, 5] > prev[:, 5],
        pool(own),
        pool(p[:, 7]) / 5000,
        pool(ready),
        gap / 1500,
        near,
        near**2,
        gap < 250,
        gap < 750,
        aim,
        angle0 < 15,
        open0,
        near * ready,
        near * active,
        near * open0,
        near * aim,
        aim * open0,
        shots[a, i],
        recent,
        active,
    ]

    def basis(d):
        return np.column_stack([np.exp(-(((d - u) / 200) ** 2)) for u in [0, 200, 400, 600, 800]])

    nav = np.c_[route / 2000, np.exp(-route / 400), np.exp(-np.maximum(route - gap, 0) / 400), ok, basis(route)]

    def motion(p0, p1):
        disp = p0[:, :3] - p1[:, :3]
        toward = eye(marker) - eye(p0)
        gain = angle(gaze(p1), toward) - angle(gaze(p0), toward)
        rate = norm(disp) / 32
        forward = (disp * gaze(p0)).sum(-1) / 32
        closing = (norm(p1[:, :3] - marker[:, :3]) - norm(p0[:, :3] - marker[:, :3])) / 32
        act = np.c_[gain / 45, angle(gaze(p0), gaze(p1)) / 45, forward, rate, rate < 0.12, closing]
        return np.c_[act, act * near[:, None], act * open0[:, None]]

    def path(k):
        v = line[:, k : k + 3]
        return np.c_[v, v * near[:, None], v * aim[:, None], v * ready[:, None], v & ~open0[:, None]]

    def team(b):
        s = shots[a, i, b] > 0
        h = x[a, 1 - b, i, 5] > x[a, 2 - b, i, 5]
        slain = shots[a, j, b] > 0
        z = np.c_[pool(s) - s, pool(h) - h, pool(s * near) - s * near, pool(h * near) - h * near, slain]
        return np.c_[z, z * near[:, None], z * open0[:, None]]

    def reports(h):
        return np.c_[h, h * near[:, None], h * open0[:, None], h * aim[:, None], h * recent[:, None]]

    h = heard[a, i]
    move = motion(p, prev)
    blocks = dict(
        base=base,
        bands=basis(gap),
        nav=nav,
        move=move,
        lag_move=motion(prev, old),
        peer_move=move[peer],
        path=path(3),
        back=path(6),
        lag_path=path(9),
        peer_path=path(12),
        team=team(0),
        old_team=team(1),
        pulse=reports(h[:, :, 0]),
        old=reports(h[:, :, 2]),
        swap=reports(h[peer, :, 0]),
        foot=reports(h[:, :1, 0]),
        guns=reports(h[:, 1:, 0]),
        total=np.c_[pool(h[:, 0, 0]), pool(h[:, 1, 0]), pool(h[:, 0, 1]), pool(h[:, 1, 1])],
    )
    direct = "base bands"
    front = direct + " nav"
    motion0 = front + " move path"
    team0 = motion0 + " team"
    pool0 = team0 + " total"
    full = pool0 + " pulse"
    specs = dict(
        base="base",
        direct=direct,
        nav=front,
        move=front + " move",
        path=motion0,
        team=team0,
        pool=pool0,
        full=full,
        flat=full.replace(" nav", ""),
        static=full.replace(" move path", ""),
        back=full.replace(" path", " back"),
        prior=full.replace(" move path", " lag_move lag_path"),
        wrong=full.replace(" move path", " peer_move peer_path"),
        old_team=full.replace(" team", " old_team"),
        old=pool0 + " old",
        swap=pool0 + " swap",
        foot=pool0 + " foot",
        guns=pool0 + " guns",
    )
    return matrix(blocks, specs)


def branches(d, t, x, forms, y, p):
    # Each conditional is fitted only on branch members in training.
    # At test time every helper receives unconditional predictions.
    for gate in ["any_trade", "late", "contact", "duel", "available"]:
        keys = ["durable", "clean", "classic", "observed", "convert"]
        labels = np.column_stack([y[k] for k in keys])
        mask = y[gate]
        assert mask[labels.any(1)].all()
        q = conditional(d, t["r"], x, forms, labels, mask, ["base"])
        for name in (
            "base",
            "full",
            "static",
            "prior",
            "wrong",
            "swap",
            "old",
            "pool",
            "old_team",
            "flat",
            "back",
            "team",
            "move",
            "nav",
        ):
            if name != "full" and gate != "duel":
                continue
            p[f"{gate}_compact_{name}"] = {k: p[name][gate] * q["base"][:, j] for j, k in enumerate(keys)}


def benchmark(d, t, m, forms, y, p):
    from exactbridge16 import partners
    from sklearn.linear_model import LogisticRegression

    r = t["r"]
    folds = list(partners(d, r, 0, "both", True))
    for name in ["base", "full", "static", "prior", "swap", "old", "pool"]:
        x = np.ascontiguousarray(m[:, forms[name][1:]])
        prob = np.zeros(len(x))
        for tr, te in folds:
            clf = LogisticRegression(C=0.025, tol=0.00003, max_iter=150)
            clf.fit(x[tr], y["durable"][tr])
            assert clf.n_iter_[0] < 150
            prob[te] = clf.predict_proba(x[te])[:, 1]
        p[f"logistic_{name}"] = dict(durable=prob)


def assess(d, t, y, split, p, rows):
    r = t["r"]
    allrows = np.ones(len(r), bool)
    scopes = {"all": allrows}
    strict = split == "strict"
    if strict:
        scopes.update(
            quiet=~t["active"],
            near=t["gap"] <= 500,
            multiple=t["allies"] >= 2,
            no_line=~t["open"],
            quiet_blocked=~t["open"] & ~t["active"],
        )
    for scope, sel in scopes.items():
        stats = bootstrap(d, r[sel])
        for key in [
            "durable",
            "clean",
            "observed",
            "classic",
            "late",
            "shot",
            "late_shot",
            "duel",
            "early_duel",
            "late_duel",
            "clean_duel",
            "convert",
            "win",
        ]:
            extra = key in ("early_duel", "late_duel", "clean_duel") and (
                not strict or scope in ("quiet", "quiet_blocked")
            )
            if key != "durable" and (not strict or scope != "all") and not extra:
                continue
            pairs = [
                ("full", "base"),
                ("full", "static"),
                ("full", "wrong"),
                ("full", "swap"),
                ("full", "old"),
                ("full", "prior"),
                ("full", "pool"),
            ]
            if extra:
                pairs = [("full", k) for k in ("old", "swap", "pool", "foot", "guns")]
            if scope == "all" and strict:
                pairs.extend([("full", k) for k in ("back", "old_team", "path", "team", "flat", "foot", "guns")])
                pairs.extend([("nav", "direct"), ("path", "nav"), ("team", "path")])
                if key in ("durable", "observed", "classic", "clean", "convert"):
                    pairs.extend(
                        [
                            ("duel_compact_full", k)
                            for k in [
                                "full",
                                "base",
                                "duel_compact_static",
                                "duel_compact_old",
                                "duel_compact_swap",
                                "duel_compact_prior",
                                "duel_compact_wrong",
                                "duel_compact_pool",
                                "duel_compact_back",
                                "duel_compact_team",
                                "duel_compact_flat",
                                "duel_compact_old_team",
                            ]
                        ]
                    )
                    pairs.extend(
                        [(gate + "_compact_full", "full") for gate in ("any_trade", "late", "available", "contact")]
                    )
            if strict and key == "durable":
                pairs.extend(
                    [
                        ("logistic_full", k)
                        for k in [
                            "logistic_base",
                            "logistic_static",
                            "logistic_swap",
                            "logistic_old",
                            "logistic_prior",
                            "logistic_pool",
                            "duel_compact_full",
                            "full",
                        ]
                    ]
                )
            for model, ref in pairs:
                z = y[key][sel]
                q = p[model][key][sel]
                a = (q - z) ** 2
                b = (p[ref][key][sel] - z) ** 2
                rows.append(
                    dict(
                        test="score",
                        split=split,
                        scope=scope,
                        label=key,
                        model=model,
                        ref=ref,
                        n=len(z),
                        rounds=len(np.unique(r[sel])),
                        hits=z.sum(),
                        rate=z.mean(),
                        forecast=q.mean(),
                        brier=a.mean(),
                        baseline=b.mean(),
                        **stats(b - a),
                    )
                )
    if not strict:
        return
    # First threshold per round. On shared clocks choose highest forecast.
    for model in [
        "base",
        "full",
        "static",
        "duel_compact_full",
        "logistic_base",
        "logistic_full",
        "logistic_static",
        "logistic_swap",
    ]:
        q = p[model]["durable"]
        for cut in (0, 0.08, 0.12, 0.16, 0.2):
            ix = first(r, t["clock"], q, q >= cut)
            if not len(ix):
                continue
            h = ix[y["durable"][ix]]
            ci = bootstrap(d, r[ix])(y["durable"][ix].astype(float))
            rows.append(
                dict(
                    test="first_call",
                    split=split,
                    model=model,
                    label="durable",
                    threshold=cut,
                    n=len(ix),
                    rounds=len(np.unique(r)),
                    hits=len(h),
                    rate=len(h) / len(ix),
                    forecast=q[ix].mean(),
                    low=ci["low"],
                    high=ci["high"],
                    series=ci["series"],
                    false=len(ix) - len(h),
                    clean=y["clean"][ix].sum(),
                    classic=y["classic"][ix].sum(),
                    observed=y["observed"][ix].sum(),
                    late_died=y["punished"][ix].sum(),
                    early=y["early"][ix].sum(),
                    no_trade=(~y["any_trade"][ix]).sum(),
                    hit_win=y["win"][h].sum(),
                    lead_s=np.median(t["wait"][h]) / 64 if len(h) else None,
                )
            )
            if model == "logistic_full" and cut == 0.16:
                for j in np.r_[h[:2], h[y["clean"][h]][:1], ix[~y["durable"][ix]][:2]]:
                    print(
                        "case",
                        r[j],
                        d.iloc[r[j]]["map"],
                        "slot",
                        t["i"][j],
                        "lost",
                        t["j"][j],
                        "tick",
                        t["clock"][j],
                        "route",
                        round(t["route"][j]),
                        "open",
                        t["open"][j],
                        "pulse",
                        t["steps"][j],
                        t["guns"][j],
                        "prob",
                        round(q[j], 3),
                        "trade",
                        t["wait"][j],
                        "clean",
                        y["clean"][j],
                        "success",
                        y["durable"][j],
                        "win",
                        y["win"][j],
                    )
    for key, levels in (
        ("duel", [0.4, 0.6]),
        ("late_duel", [0.10, 0.16]),
        ("clean_duel", [0.10, 0.16]),
        ("shot", [0.4, 0.6]),
    ):
        for name in ["full", "pool", "swap", "old"]:
            q = p[name][key]
            for cut in levels:
                ix = first(r, t["clock"], q, q >= cut)
                if not len(ix):
                    continue
                h = ix[y[key][ix]]
                delay = t["fire" if key == "shot" else "delay"][h]
                ci = bootstrap(d, r[ix])(y[key][ix].astype(float))
                rows.append(
                    dict(
                        test="first_contact",
                        split=split,
                        label=key,
                        model=name,
                        n=len(ix),
                        rounds=len(np.unique(r)),
                        hits=len(h),
                        rate=len(h) / len(ix),
                        lead_s=np.median(delay) / 64 if len(h) else None,
                        lead1=(delay >= 64).sum(),
                        forecast=q[ix].mean(),
                        threshold=cut,
                        low=ci["low"],
                        high=ci["high"],
                        false=len(ix) - len(h),
                        series=ci["series"],
                        durable=y["durable"][ix].sum(),
                        hit_win=y["win"][h].sum(),
                    )
                )
    # Count overlapping outcomes from earlier deaths by the same killer.
    for key in ["durable", "early_duel", "late_duel", "clean_duel"]:
        sel = y[key]
        clocks = t["clock"][sel] + (t["wait" if key == "durable" else "delay"][sel])
        events = np.unique(np.c_[r[sel], t["i"][sel], clocks], axis=0)
        rows.append(
            dict(
                test="overlap",
                split=split,
                label=key,
                n=len(r),
                hits=sel.sum(),
                rounds=len(np.unique(r[sel])),
                unique_events=len(events),
            )
        )
    # Per-death ranking keeps the no-trade denominator in the first test.
    a = t["a"]
    for key, q in dict(
        nearest=-t["gap"], route=-t["route"], ridge=p["full"]["durable"], logit=p["logistic_full"]["durable"]
    ).items():
        ix = first(a, a, q, allrows)
        assert np.array_equal(a[ix], np.arange(len(ix)))
        comp = first(a, a, -t["gap"], allrows)
        possible = np.bincount(a, y["durable"]) > 0
        for scope, sel in dict(all=np.ones(len(ix), bool), possible=possible).items():
            success = y["durable"][ix[sel]]
            stats = bootstrap(d, r[ix[sel]])
            rows.append(
                dict(
                    test="rank",
                    split=split,
                    label="durable",
                    model=key,
                    ref="nearest",
                    scope=scope,
                    n=sel.sum(),
                    hits=success.sum(),
                    rate=success.mean(),
                    **stats(success.astype(float) - y["durable"][comp[sel]]),
                )
            )


def main():
    d = development()[0]
    t, x, shots, heard, y = prepare(d)
    m, specs = design(d, t, x, shots, heard)
    rows = []
    print(
        "helpers, deaths, rounds, route fallback",
        len(t["r"]),
        len(np.unique(t["a"])),
        len(np.unique(t["r"])),
        (~t["ok"]).sum(),
        flush=True,
    )
    for split, p in forecast(d, t, m, specs, y):
        if split == "strict":
            branches(d, t, m, specs, y, p)
            benchmark(d, t, m, specs, y, p)
        assess(d, t, y, split, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "magnoliaview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
