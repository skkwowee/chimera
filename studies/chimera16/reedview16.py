"""Personal exposure of potential C4 escorts at development preplant clocks.

Every live T other than the current carrier is a candidate, including
separated players with no implied intent to escort. Assume friendly
telemetry and public rosters. Use Havenview's map routes and shared
activity, own and teammate movement, readiness and estimated screen
contact. Anonymous step bins are Marshview's 125ms in-range estimates
after removing bins with potential friendly sounds. Missing messages
count as absent. No unseen enemy coordinates or identifying inputs.
Neither audibility, actual perception nor protection is known.

Quayview clocks follow each player regardless of subsequent transfers.
Require no own gunfire, opposing HP exchange, opposing kill, own death
or plant in ticks +1..63. Targets must occur within ten seconds and
strictly before any plant. Missing events and earlier contact count
as failures. Fire is discharging a gun, Hit and Give are receiving and
dealing opposing gun HP, Contact is either and Fight adds Fire. Down
is any death. Advantage is Give before Hit and Exposed the reverse.
Survive means Give and no Down within that observation window.
Ties are neither direction. These outcomes overlap. Verify five-second
incoming and outgoing times against a separate pair-label cache.

Near means within 900 XYZ units with carrier outside plant zone and not
holding C4 as active item. Quiet also requires no personal HP decline,
gunfire or sampled enemy screen presence over one second. Approach adds
a 1400-unit carrier route limit to Near. Multi adds two live non-holders
to Near, where the other player need not be close. Ridge refits use all
candidates. Shared uses carrier and side context, Role adds individual
equipment, engagement and position, Motion adds movement, Lag shifts
movement one second and Swap substitutes a cyclic non-holder, self if
alone. Total adds team and carrier pulse counts. Cue adds own counts,
Prior shifts them one second, Peer substitutes the cyclic teammate.
Cover adds the candidate's estimated alignment with projected carrier
front probes. Old uses stale yaw and Wrong reassigns yaw among escorts.

Rank is a separate question among at least two Near players. Require
everyone in this group to pass the one-second lead rule and a unique
earliest participant in the stated event. Ranking evaluation conditions
on this outcome only after predicting. Rank5 also requires event within
five seconds and Rank_quiet requires all Near players quiet. Top accuracy
gives fractional credit for tied scores. Front ranks only by shortest
route to carrier's nearer site. Nearest ranks by distance to the carrier.
Plain variants sort marginal ten-second probabilities. Rank variants
fit pairwise logistic differences of the actual earliest participant
against each alternative in training, weighting each clock equally.
Terrain adds static route and map ray features. Fan adds the player's
direction from each living teammate relative to gaze and displacement,
approach speed and route interactions. Stale substitutes one-second-old
formation. Static exposure approximations use Mapopen probes.

Named estimates unconditional probability of the specified player being
the unique timely first Contact participant. Chance predicts any such
event from carrier inputs and pooled candidate states and is split by
softmax of Fan scores. Unconditional Brier compares candidate scores
against equal, deterministic shortest-route, fitted route-only Distance,
basic pairwise Rank and Terrain allocations of the same chance.
Fixed_first compares slot picks on identical first Named .35 alerts.
These first alerts do not filter by realized outcomes. Other counts
wrong-player misses. Rank early counts disqualified clocks. First early
uses the player's disqualifiers, or any candidate's for Named. None
counts lack of any tracked personal or plant event, overlapping Other.
Possible counts rounds with any target. Lead and Delay are median seconds
to the named player's first tracked event and target on successful calls.

All fits exclude both held teams, map and tournament. Positive gain means
lower Brier or higher top accuracy. Pointwise 95% series bootstrap intervals
hold scores and calls fixed. First calls take earliest qualifying pause
per round, highest probability then lowest slot. Calibration intervals
refer to observed minus predicted. Exploratory, no multiplicity adjustment.

Local r is development row, ix Quayview index, c carrier, j observer.
Named is meaningful only with n_near >=2. Winner, first, shot, lag,
outgoing, death, plant_lag and planter are outcome-only. Delays are raw
ticks through +640, 999 if absent, planter -1 if missing."""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from havenview16 import design
from history16 import OUT, development
from quayview16 import events
from rotateroute16 import bootstrap


def data(d, h):
    v, x, f = design(d, h)
    ix, j = np.where(v["ally"])
    r = v["r"][ix]
    c = v["c"][ix]
    n = len(r)
    row = np.arange(n)
    assert np.all(c != j)
    with np.load(OUT / "quayview-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        np.testing.assert_array_equal(z["c"][ix], c)
        drawn = z["drawn"][ix]
    with np.load(OUT / "radargrid-local.npz") as z:
        route = z["dist"][r, v["site"][ix], :, :5, 0]
    dist = v["dist"][ix]
    target = route[row, -1, j]
    gap = v["near"][ix, j]
    ahead = target < dist - 150
    ally = v["ally"][ix]
    other = ally & (np.arange(5) != j[:, None])
    closest = np.where(other, v["near"][ix], 1e6).min(1)
    nearest = gap <= closest
    front = target <= np.where(other, route[:, -1], 1e6).min(1)
    # Cyclic assignment to another currently alive non-holder.
    order = (j[:, None] + np.arange(1, 6)) % 5
    peer = order[row, ally[row[:, None], order].argmax(1)]
    assert np.all((j != peer) == other.any(1))
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        idx = np.full((len(d), 10), -1)
        idx[z["r"], z["j"]] = np.arange(len(z["r"]))
        loc = idx[r, :5]
        np.testing.assert_array_equal(loc >= 0, v["live"][ix])
        count = z["bits"][loc].sum(-1) * v["live"][ix, :, None]
    bins = count[row, j, 0]
    old_bins = count[row, j, 1]
    np.testing.assert_array_equal(bins > 0, v["peer_step"][ix, j])
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j]
    armed = v["escort"][ix, j]
    hp = h[r, -1, j, 5]
    quiet = ~v["peer_contact"][ix, j]
    shot = v["peer_shot"][ix, j]
    pace = np.linalg.norm(h[r, -1, j, :2] - h[r, -2, j, :2], axis=1)
    progress = v["advance"][ix, j]
    reach = np.exp(-target / 600)
    close = np.exp(-gap / 600)
    lead = (dist - target).clip(-1200, 1200) / 1200
    role = np.c_[
        drawn,
        gap / 2500,
        close,
        gap < 450,
        nearest,
        target / 2500,
        reach,
        ahead,
        lead,
        front,
        armed,
        np.eye(6)[gear[:, 0].astype(int)],
        gear[:, 1].clip(0, 30) / 30,
        gear[:, 2],
        hp / 100,
        h[r, -1, j, 6] / 100,
        h[r, -1, j, 7] / 5000,
        h[r, -1, j, 11],
        h[r, -3, j, 5] > hp,
        quiet,
        shot,
        abs(h[r, -1, j, 4]) / 45,
        (shot & armed),
        close * armed,
        quiet * reach,
        drawn * reach,
    ]

    def motion(slot, age):
        now = h[r, -1 - age, slot]
        before = h[r, -2 - age, slot]
        prior = h[r, -3 - age, slot]
        stride = now[:, :2] - before[:, :2]
        speed = np.linalg.norm(stride, axis=1) / 125
        previous = np.linalg.norm(before[:, :2] - prior[:, :2], axis=1) / 125
        along = (np.c_[np.cos(np.deg2rad(now[:, 3])), np.sin(np.deg2rad(now[:, 3]))] * stride).sum(1) / 125
        gain = (route[row, -3 - age, slot] - route[row, -1 - age, slot]).clip(-250, 250) / 250
        turn = abs(wrap(now[:, 3] - before[:, 3])) / 90
        yaw = np.cos(np.deg2rad(now[:, 3] - h[r, -1 - age, c, 3]))
        old = np.linalg.norm(prior[:, :3] - h[r, -3 - age, c, :3], axis=1)
        recent = np.linalg.norm(now[:, :3] - h[r, -1 - age, c, :3], axis=1)
        spread = (recent - old).clip(-450, 450) / 450
        return np.c_[
            speed,
            previous,
            speed - previous,
            speed < 0.1,
            speed > 0.65,
            turn,
            turn > 0.5,
            along,
            gain,
            gain * lead,
            gain * reach,
            spread,
            spread * close,
            yaw,
            close * yaw,
            yaw * lead,
            speed * quiet,
        ]

    def cue(slot, age):
        a, b = count[row, slot, age : age + 2].T / 4
        return np.c_[
            a, b, a * b, a > 0, b > 0, (a + b) > 0.5, a * quiet, a * armed, a * close, a * lead, a * reach, b * reach
        ]

    def cover(slot, mode):
        flag = v[mode][ix, slot]
        return np.c_[flag, flag * reach, flag * close, flag * quiet, flag * bins / 4, flag * lead, flag * ahead]

    blocks = dict(
        shared=x[ix][:, f["activity"]],
        role=role,
        motion=motion(j, 0),
        lag=motion(j, 2),
        swap=motion(peer, 0),
        total=np.c_[count.sum(1) / 4, count[row, c] / 4, (count > 0).sum(1)],
        cue=cue(j, 0),
        prior=cue(j, 2),
        peer=cue(peer, 0),
        cover=cover(j, "aid"),
        old=cover(j, "aid_old"),
        wrong=cover(j, "aid_wrong"),
    )
    cols = {}
    start = 0
    for key, a in blocks.items():
        cols[key] = np.arange(start, start + a.shape[1])
        start += a.shape[1]

    def build(*names):
        return np.concatenate([cols[name] for name in names])

    active = ["shared", "role"]
    plans = dict(shared=build("shared"), role=build(*active))
    for name in ["motion", "lag", "swap"]:
        plans[name] = build(*active, name)
    active += ["motion", "total"]
    plans["total"] = build(*active)
    for name in ["cue", "prior", "peer"]:
        plans[name] = build(*active, name)
    for name in ["cover", "old", "wrong"]:
        plans[name] = build(*active, "cue", name)
    x = np.column_stack(list(blocks.values()))
    assert np.isfinite(x).all()
    t = dict(
        r=r,
        j=j,
        c=c,
        ix=ix,
        gap=gap,
        dist=dist,
        route=target,
        progress=progress,
        ahead=ahead,
        zone=v["zone"][ix],
        drawn=drawn,
        quiet=quiet,
        armed=armed,
        bins=bins,
        old_bins=old_bins,
        aligned=v["aid"][ix, j],
        nearest=nearest,
        front=front,
        hp=hp,
        item=gear[:, 0],
        travel=pace,
        site=v["site"][ix],
        count=v["count"][ix],
        opp=v["opp"][ix],
    )
    return t, x, plans


def outcomes(d, t):
    r, j = t["r"], t["j"]
    a, u = events(d, dict(r=r, c=j))
    valid = u["first"] >= 64
    give = valid & (u["outgoing"] < u["plant_lag"])
    hit = a["hit"]
    contact = give | hit
    fight = contact | a["fire"]
    y = dict(
        fire=a["fire"],
        hit=hit,
        give=give,
        down=a["down"],
        contact=contact,
        fight=fight,
        advantage=give & (u["outgoing"] < u["lag"]),
        exposed=hit & (u["lag"] < u["outgoing"]),
        survive=give & ~a["down"],
    )
    # Cross-check the shorter historical objective-independent gun labels.
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    g = np.where(g == 0, 999, g)
    rows = np.arange(len(r))
    for name, delay in [("lag", g[rows, :, j].min(1)), ("outgoing", g[rows, j].min(1))]:
        np.testing.assert_array_equal(np.where(u[name] <= 320, u[name], 999), delay)
    return y, u


def masks(t):
    outside = ~(t["zone"] | t["drawn"])
    near = outside & (t["gap"] <= 900)
    return dict(
        all=t["r"] >= 0,
        near=near,
        quiet=near & t["quiet"],
        approach=near & (t["dist"] <= 1400),
        multi=near & (t["count"] >= 3),
    )


def trajectories(h, t):
    r, j, c = t["r"], t["j"], t["c"]
    with np.load(OUT / "radargrid-local.npz") as z:
        loc = z["dist"][r, :, :, :5]
    row = np.arange(len(r))
    same = loc[row, t["site"], :, j]
    other = loc[row, 1 - t["site"], :, j]
    both = loc[:, :, -1, :, 0].min(1)
    route = same[:, -1, 0]
    alt = other[:, -1, 0]
    line = same[:, -1, 1]
    short = np.minimum(route, alt)
    live = h[r, -1, :5, 5] > 0
    valid = live & (np.arange(5) != j[:, None])
    front = short <= np.where(valid, both, 1e6).min(1)
    with np.load(OUT / "mapopen-local.npz") as z:
        ids = np.full((len(h), 10), -1)
        ids[z["r"], z["j"]] = np.arange(len(z["r"]))
        assert (ids[r, j] >= 0).all()
        probe = z["x"][ids[r, j]]
    terrain = np.c_[
        short / 1000,
        alt / 1000,
        line / 1000,
        other[:, -1, 1] / 1000,
        alt < route,
        front,
        front * (short > 1400),
        np.exp(-short / 700),
        np.exp(-line / 700),
        np.exp(-alt / 700),
        probe[:, :4] / [64, 32, 32, 12],
        probe[:, 5:8] / [32, 32, 12],
        probe[:, 8:11] / [32, 32, 12],
    ]

    def fan(age):
        pose = h[r, -1 - age, :5]
        before = h[r, -3 - age, :5]
        body = pose[row, j]
        yaw = np.deg2rad(pose[:, :, 3])
        gaze = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
        delta = body[:, None, :2] - pose[:, :, :2]
        distance = np.linalg.norm(delta, axis=-1)
        vec = delta / np.maximum(distance[:, :, None], 1)
        step = pose[:, :, :2] - before[:, :, :2]
        # Positive means the escort is ahead along a teammate's aim or travel.
        heading = (vec * gaze).sum(-1)
        push = (vec * step).sum(-1) / 250
        face = (vec * gaze[row, j, None]).sum(-1)
        away = (vec * step[row, j, None]).sum(-1) / 250
        weight = valid * np.exp(-distance / 850)

        def pool(a):
            return np.c_[(weight * a).sum(1), (weight * a).max(1), a[row, c]]

        gain = (same[:, -3 - age, 0] - same[:, -1 - age, 0]).clip(-250, 250) / 250
        gain2 = (other[:, -3 - age, 0] - other[:, -1 - age, 0]).clip(-250, 250) / 250
        speed = np.linalg.norm(step[row, j], axis=1) / 250
        return np.c_[
            pool(heading),
            pool(push),
            pool(face),
            pool(away),
            pool(heading * face),
            weight.sum(1),
            weight.max(1),
            speed,
            gain,
            gain2,
            np.where(alt < route, gain2, gain),
            speed * t["front"],
            gain * (route > 1400),
            front * gain,
            front * speed,
            short * gain / 1500,
        ]

    return terrain, fan(0), fan(2)


def ranking(d, h, t, x, plans, y, u, p, rows):
    from commitjoint16 import fitlog

    terrain, fan, old = trajectories(h, t)
    plans = plans.copy()
    start = x.shape[1]
    x = np.c_[x, terrain, fan, old]
    a = np.arange(start, start + terrain.shape[1])
    b = np.arange(a[-1] + 1, a[-1] + 1 + fan.shape[1])
    plans.update(
        distance=np.array([plans["role"][len(plans["shared"]) + 5]]),
        terrain=np.r_[plans["cover"], a],
        fan=np.r_[plans["cover"], a, b],
        stale=np.r_[plans["cover"], a, b + len(b)],
    )
    from exactbridge16 import partners
    from scipy.special import softmax
    from sklearn.linear_model import LogisticRegression

    take = np.flatnonzero(masks(t)["near"])
    groups, first, g, count = np.unique(t["r"][take], return_index=True, return_inverse=True, return_counts=True)
    width = count.max()
    offset = np.arange(width)
    valid = offset < count[:, None]
    index = np.zeros(valid.shape, int)
    index[valid] = take
    okfirst = np.where(valid, u["first"][index], 999).min(1) >= 64
    np.testing.assert_allclose(x[:, plans["distance"][0]], t["route"] / 2500)
    stacked = x[index]
    fields = {}

    def align(v):
        return np.where(valid, v[index], -np.inf)

    for key, delay in dict(
        contact=np.minimum(u["lag"], u["outgoing"]), hit=u["lag"], give=u["outgoing"], down=u["death"], fire=u["shot"]
    ).items():
        times = np.where(valid & (delay[index] < u["plant_lag"][index]), delay[index], 999)
        early = times.min(1)
        winner = (times == early[:, None]) & valid
        unique = winner.sum(1) == 1
        eligible = count >= 2
        arrival = eligible & okfirst & (early <= 640)
        label = arrival & unique
        choices = dict(nearest=align(-t["gap"]), front=align(-t["route"]), uniform=align(np.zeros(len(x))))
        for name in ["role", "motion", "cue", "cover", "peer", "prior", "wrong"]:
            choices[name] = align(p[name][:, list(y).index(key)])
        if key == "contact":
            # Pairwise winner vs each other candidate, weighted to one
            # training observation per pause, and no intercept.
            at, loser = np.where(label[:, None] & valid & ~winner)
            winner_col = winner.argmax(1)
            contrast = stacked[at, winner_col[at]] - stacked[at, loser]
            weights = 1 / (count[at] - 1)
            scores = {
                name: np.zeros(index.shape)
                for name in [
                    "distance",
                    "role",
                    "motion",
                    "cue",
                    "peer",
                    "prior",
                    "cover",
                    "wrong",
                    "terrain",
                    "fan",
                    "stale",
                ]
            }
            # Fit a separate probability of a single timely contact event.
            carrier = x[take[first]][:, plans["shared"]]
            traits = np.column_stack(
                [
                    t[k]
                    for k in [
                        "bins",
                        "old_bins",
                        "armed",
                        "quiet",
                        "aligned",
                        "ahead",
                        "travel",
                        "progress",
                        "route",
                        "gap",
                    ]
                ]
            )
            cube = traits[index] / [4, 4, 1, 1, 1, 1, 125, 250, 1000, 900]
            context = np.c_[
                carrier,
                count,
                np.where(valid[:, :, None], cube, -1e4).max(1),
                np.where(valid[:, :, None], cube, 1e4).min(1),
                (cube * valid[:, :, None]).sum(1) / count[:, None],
            ]
            chance = np.full(len(groups), np.nan)
            demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[groups]
            _, rep, slot = np.unique(demo, return_index=True, return_inverse=True)
            seen = np.zeros(len(groups), int)
            for train, test in partners(d, groups[rep], 0, "both", True):
                keep = train[slot[at]]
                target = test[slot]
                seen[target] += 1
                domain = train[slot] & eligible
                chance[target] = fitlog(context[domain], label[domain], 0.12).predict_proba(context[target])[:, 1]
                for name in scores:
                    cols = plans[name]
                    matrix = contrast[keep][:, cols]
                    yy = np.r_[np.ones(len(matrix)), np.zeros(len(matrix))]
                    w = weights[keep]
                    m = LogisticRegression(C=0.12, fit_intercept=False, solver="newton-cholesky", max_iter=40)
                    m.fit(np.vstack([matrix, -matrix]), yy, sample_weight=np.r_[w, w] / 2)
                    assert m.n_iter_[0] < 40
                    scores[name][target] = stacked[target][:, :, cols] @ m.coef_[0]
            assert (seen == 1).all()
            for name, z in scores.items():
                choices["rank_" + name] = np.where(valid, z, -np.inf)
            fields["distance"] = np.zeros(len(x))
            fields["distance"][take] = softmax(choices["rank_distance"], axis=1)[valid]
            fields["rank"] = np.zeros(len(x))
            fields["rank"][take] = softmax(choices["rank_cover"], axis=1)[valid]
            fields["mapshare"] = np.zeros(len(x))
            fields["mapshare"][take] = softmax(choices["rank_terrain"], axis=1)[valid]
            fields["fan"] = np.zeros(len(x))
            fields["fan"][take] = softmax(choices["rank_fan"], axis=1)[valid]
            fields["chance"] = np.zeros(len(x))
            fields["chance"][take] = np.where(eligible, chance, 0)[g]
            fields["named"] = fields["chance"] * fields["fan"]
            fields["n_near"] = np.zeros(len(x), int)
            fields["n_near"][take] = count[g]
            fields["winner"] = np.zeros(len(x), bool)
            fields["winner"][take] = (label[:, None] & winner)[valid]
        # Conditional top-one accuracy with fractional credit for ties.
        # No ranking evaluation clock is selected by a realized winner until
        # after scoring. All opportunities also count for unconditional rate.
        top = {}
        for name, z in choices.items():
            best = (z == z.max(1)[:, None]) & valid
            top[name] = (best * winner).sum(1) / best.sum(1)
        tests = [("cover", ref) for ref in ["uniform", "front", "nearest", "role", "motion", "peer", "prior", "wrong"]]
        if key == "contact":
            tests.extend(
                ("rank_cover", ref)
                for ref in ["cover", "rank_role", "rank_motion", "rank_peer", "rank_prior", "rank_wrong"]
            )
            tests.extend(("rank_fan", ref) for ref in ["rank_cover", "rank_terrain", "rank_stale", "front", "uniform"])
        for scope, yes in [
            ("rank", label),
            ("rank5", label & (early <= 320)),
            ("rank_quiet", label & np.all(t["quiet"][index] | ~valid, axis=1)),
        ]:
            if not yes.any():
                continue
            ci = bootstrap(d, groups[yes])
            for name, ref in tests:
                a = top[name][yes]
                b = top[ref][yes]
                rows.append(
                    dict(
                        scope=scope,
                        target=key,
                        model=name,
                        ref=ref,
                        n=len(a),
                        observed=a.sum(),
                        rate=a.mean(),
                        baseline=b.mean(),
                        eligible=eligible.sum(),
                        tie=(arrival & ~unique).sum(),
                        early=(eligible & ~okfirst).sum(),
                        delay=np.median(early[yes]) / 64,
                        **ci(a - b),
                    )
                )
    return fields


def evaluate(d, t, x, plans, y, u, p, rows, extra):
    from marshview16 import first

    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    eligible = masks(t)
    tasks = list(y)
    pairs = [
        ("role", "shared"),
        ("motion", "role"),
        ("motion", "lag"),
        ("motion", "swap"),
        ("total", "motion"),
        ("cue", "total"),
        ("cue", "peer"),
        ("cue", "prior"),
        ("cover", "cue"),
        ("cover", "old"),
        ("cover", "wrong"),
    ]
    cuts = dict(hit=0.35, give=0.30, fire=0.50, down=0.30, contact=0.45, fight=0.50)
    for name, mask in eligible.items():
        ci = bootstrap(d, r[mask])
        for key in cuts:
            pos = tasks.index(key)
            label = y[key][mask]
            for model, ref in pairs:
                v = p[model][mask, pos]
                b = p[ref][mask, pos]
                err = (v - label) ** 2
                base = (b - label) ** 2
                rows.append(
                    dict(
                        scope=name,
                        target=key,
                        model=model,
                        ref=ref,
                        n=len(label),
                        observed=label.sum(),
                        rate=label.mean(),
                        estimate=v.mean(),
                        brier=err.mean(),
                        baseline=base.mean(),
                        **ci(base - err),
                    )
                )
    win = extra["winner"]
    multi = extra["n_near"] >= 2
    anywin = np.bincount(r, win, minlength=len(d)) > 0
    check = np.bincount(r, extra["named"], minlength=len(d))
    np.testing.assert_allclose(check[r[multi]], extra["chance"][multi])
    np.testing.assert_array_equal(np.bincount(r, win, minlength=len(d)), anywin)
    minimum = np.full(len(d), 999)
    np.minimum.at(minimum, r[multi], u["first"][multi])
    timely = minimum[r] >= 64
    hp = np.minimum(u["lag"], u["outgoing"])
    relative = dict(
        hit=u["lag"],
        give=u["outgoing"],
        fire=u["shot"],
        down=u["death"],
        contact=hp,
        fight=np.minimum(hp, u["shot"]),
        named=hp,
    )

    def alert(key, name, mask, prob, cut):
        label = win if key == "named" else y[key]
        a = first(t, seq, mask & (prob >= cut), prob)
        if not len(a):
            return
        correct = a[label[a]]
        ci = bootstrap(d, r[a])
        residual = ci(label[a] - prob[a])
        miss = a[~label[a]]
        early = ~timely if key == "named" else u["first"] < 64
        assert not early[correct].any()
        positive = np.unique(seq[mask & label])
        rows.append(
            dict(
                scope="first_" + name,
                target=key,
                model="fan" if key == "named" else "cover",
                n=len(a),
                eligible=len(np.unique(seq[mask])),
                possible=len(positive),
                cut=cut,
                observed=len(correct),
                false=len(miss),
                rate=label[a].mean(),
                estimate=prob[a].mean(),
                brier=np.mean((prob[a] - label[a]) ** 2),
                cal_low=residual["low"],
                cal_high=residual["high"],
                series=residual["series"],
                early=early[a].sum(),
                none=(u["first"][a] == 999).sum(),
                lead=np.median(u["first"][correct]) / 64,
                delay=np.median(relative[key][correct]) / 64,
                other=anywin[r[miss]].sum() if key == "named" else np.nan,
                **{k: v[a].sum() for k, v in y.items()},
            )
        )

    for key, cut in cuts.items():
        for scope in ["near", "quiet", "approach"]:
            alert(key, scope, eligible[scope], p["cover"][:, tasks.index(key)], cut)
    for cut in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        alert("named", "multi", multi, extra["named"], cut)
    # Fix actual alert clocks and compare the slot named, and compare
    # unconditional Brier against splitting mass on raw route or equal odds.
    clocks, idx = np.unique(r[multi], return_index=True)
    k = np.flatnonzero(multi)[idx]
    dist = np.full(len(d), np.inf)
    np.minimum.at(dist, r[multi], t["route"][multi])
    front = multi & (dist[r] == t["route"])
    total = np.bincount(r, front, minlength=len(d))
    models = dict(
        front=front / np.maximum(1, total[r]),
        uniform=1 / extra["n_near"].clip(min=1),
        rank=extra["rank"],
        distance=extra["distance"],
        terrain=extra["mapshare"],
        fan=extra["fan"],
    )
    named = extra["named"]
    refit = first(t, seq, multi & (named >= 0.35), named)
    ci = bootstrap(d, r[refit])
    groups = bootstrap(d, r[multi])
    for name, share in models.items():
        score = extra["chance"] * share
        loss = (score[multi] - win[multi]) ** 2
        err = (named[multi] - win[multi]) ** 2
        rows.append(
            dict(
                scope="unconditional",
                target="named",
                model="fan",
                ref=name,
                n=multi.sum(),
                brier=err.mean(),
                baseline=loss.mean(),
                **groups(loss - err),
            )
        )
        best = np.zeros(len(d))
        np.maximum.at(best, r[multi], share[multi])
        top = multi & (share == best[r])
        denom = np.bincount(r, top, minlength=len(d))
        credit = np.bincount(r, top & win, minlength=len(d)) / denom.clip(min=1)
        counter = credit[r[refit]]
        actual = win[refit]
        rows.append(
            dict(
                scope="fixed_first",
                target="named",
                model="fan",
                ref=name,
                n=len(actual),
                observed=actual.sum(),
                rate=actual.mean(),
                baseline=counter.mean(),
                **ci(actual - counter),
            )
        )
    chance = extra["chance"][k]
    rows.append(
        dict(
            scope="opportunity",
            model="chance",
            target="named",
            n=len(k),
            observed=anywin[clocks].sum(),
            rate=anywin[clocks].mean(),
            estimate=chance.mean(),
            brier=np.mean((chance - anywin[clocks]) ** 2),
        )
    )


def run():
    d, h = development()[:2]
    t, x, spec = data(d, h)
    y, u = outcomes(d, t)
    p = fit(d, t["r"], x, np.column_stack(list(y.values())), spec)
    rows = []
    extra = ranking(d, h, t, x, spec, y, u, p, rows)
    evaluate(d, t, x, spec, y, u, p, rows, extra)
    pd.DataFrame(rows).to_csv(OUT / "reedview.csv", index=False, float_format="%.9g")
    scores = {k: p["cover"][:, i] for i, k in enumerate(y)}
    np.savez_compressed(OUT / "reedview-local.npz", **t, **u, **scores, **extra)


if __name__ == "__main__":
    run()
