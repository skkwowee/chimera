"""Orpiment. After a CT is wounded, which site needs coverage?

Garnet preplant development wounds with CT injured, shooter and victim
still alive, another CT live and no deaths on the tick. At +32 ticks
also require a continuing preplant round with no intervening deaths.
Separate refits at each age. All living CTs contribute. Shared friendly
poses, motion, resources, fire, damage taken, public counts and anonymous
screen and sound estimates only. Shooter identity is used to define the
cohort alone. Garnet screens approximate sight with scope, static walls,
smoke and reported flash. These are replay proxies. The demo cannot
show what a player heard, saw, intended or communicated.

Use half a second of step and gun estimates grouped into 125ms bins per
CT. Scorodite uses 1100 and 2000 units respectively and suppresses bins
with in-range friendly activity except self. Use the interpolated poses
through the decision, combine bearings within each bin, then quantize
to 30 degrees relative to current facing. Missing channels act as silent.
For each report, weight possible locations across downsampled static
map nodes by angular error and range. Single averages the resulting
site-access scores independently. Full also asks whether all reporting
CTs in the same bin are compatible with a shared source. Bins need not
have a common source. No true emitter is matched to a hypothesis. The
model gets only aggregate site scores, never inferred positions.
These calculations ignore sound occlusion and actual communication.

Primary comparison at impact on three-way Brier for site of plant
within 20 seconds or no plant, Full vs Counts. Counts includes current
cue bins localized by listener position; pooled omits their assignment.
Wrong shifts reports to the next living CT, Old uses the preceding half
second, Delay rotates bins by listener, Mirror reverses all bearings.
Rewind replaces movement with the preceding quarter-second motion.
Step and Gun add the direction scores for that channel to Counts.
Sites follow gapradar's first and second public footprints in 3D
(left then right on radar, upper then lower on Nuke). These indices
are not game letters. No-event includes early elimination.

Rotate counts at least one other CT arriving from the opposite side
at four seconds after injury, >300u toward the named site, >350u more
than toward the other, >=300u displaced, remaining alive and preplant
at that sample. It is an observed shift, not a judgment of good play.
Coverage means a living CT within 750 route units then, vacant its
absence, restricted to open rounds. Early plant and terminal states
retain their mass as separate outcomes. Joint is rotate and a later
plant there by the 20-second limit. Loss means first CT nearest that
site died within 4 seconds of injury, including earlier round ends.
Fight means this CT deals or receives opposing gun HP in that time.

Ridge models use unpenalized intercept. Direct predicts each site,
normalizing only if sum exceeds one. Split predicts any plant and
conditional destination. Same takes the probability of any plant from
Counts_split and its conditional site assignment from Full_split.
Coarse quantizes to 90 degrees. Stage forecasts four-second status
then integrates separate
training fits for each continuing state. When fitting CT win it uses
the mean across sites. No held outcomes used in predictions. Strict
excludes both teams, event and map. Teams allows that map and Maps
excludes only the map. Series intervals hold forecasts fixed. Episodes
overlap. First is first qualifying wound per round. Calls are first
threshold crossing, then highest probability, earlier row on ties.
Log fits are exploratory logistic models. Home and away statistics
enter the team model by their mean and unsigned difference. Predict
plant on either site, then site given plant via the signed difference,
augmenting training positives by exchanging the sites. Use clipped
training scales with logistic penalty 100. Log_choice keeps overall
plant risk from Counts_log and site assignment from Full_log.
Which scores location accuracy on true plants and binary Brier of
any plant on all eligible readings. Peak shows the top-site rate in
each probability bin before first-alert filtering.
Lead measures seconds to the named plant on hits. Five counts hits at
least five seconds early. Secondary contrasts and cuts exploratory.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from epidotecue16 import angle
from gapfresh16 import rotate
from hemimorphiteview16 import folds, listen, load, norm, ridge
from history16 import DEST, OUT
from radargrid16 import graph, routes, sites
from rotateroute16 import bootstrap
from scipy.spatial import cKDTree

TICK = 64


def signals(b, raw, q, age, yaw, width=30):
    a = listen(b, raw, q["ids"], age)
    on = (norm(a) > 1.0e-5) & q["valid"][:, :, None, None]
    origin = yaw[:, :, None, None]
    yaw = origin + width * np.rint(wrap(angle(a) - origin) / width)
    return on.reshape(len(on), 5, 8), yaw.reshape(len(on), 5, 8)


def arcs(nodes, values, pose, on, yaw):
    # Evaluate all eight bins. Only return scores of the two public sites.
    n = len(on)
    weight = np.zeros((n, 2, 2, 5), float)
    r, j, k = np.where(on)
    if not len(r):
        return weight
    # Pooled score of proximity to each objective under one or all CT reports.
    span = np.linalg.norm(nodes[None, None] - pose[:, :, None], axis=3)
    vector = nodes[None, None, :, :2] - pose[:, :, None, :2]
    rays = vector / np.linalg.norm(vector, axis=-1, keepdims=True).clip(0.01)
    theta = np.deg2rad(yaw[r, j, k])
    dot = (rays[r, j] * np.stack([np.cos(theta), np.sin(theta)], 1)[:, None]).sum(2)
    inside = span[r, j] <= np.where(k < 4, 1100, 2000)[:, None]
    density = np.exp(8 * (dot - 1)) * inside
    single = density @ values / density.sum(1, keepdims=True).clip(1.0e-9)
    means = np.zeros((n, 8, 2))
    np.add.at(means, (r, k), single)
    count = on.sum(1)
    means /= count[:, :, None].clip(1)
    shared = np.ones((n, 8, len(nodes)))
    np.multiply.at(shared, (r, k), 0.01 + density)
    both = shared @ values / shared.sum(2, keepdims=True).clip(1.0e-9)
    for code in range(2):
        block = slice(4 * code, 4 * code + 4)
        paired = (count[:, block] >= 2)[..., None]
        loc = means[:, block]
        consensus = both[:, block] * paired
        weight[:, :, code] = np.stack(
            [loc.max(1), loc.sum(1) / 4, consensus.max(1), consensus.sum(1) / 4, (consensus - loc * paired).sum(1) / 4],
            2,
        )
    return weight


def map_info(d, t, q, b, raw, x):
    m = d.iloc[q["r"]].reset_index(drop=True)
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    n = len(m)
    plant = np.zeros((n, 4))
    for (series, demo), ix in m.groupby(["series", "demo"]).indices.items():
        clock = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        plant[ix] = clock[m["round"].to_numpy()[ix] - 1]
    np.testing.assert_allclose(
        np.where(np.isfinite(plant[:, 0]), plant[:, 0], np.inf) + b["start"][q["ids"]], b["plant"][q["ids"]]
    )
    zone = np.full(n, -1)
    dist = np.zeros((n, 2, *x.shape[1:3]))
    center = np.empty((n, 2, 3))
    live = q["valid"]
    on, yaw = signals(b, raw, q, t, x[:, 2, :, 3])
    stale, old = signals(b, raw, q, t - 32, x[:, 0, :, 3])
    row = np.arange(n)[:, None]
    peer = rotate(np.c_[live, live])[:, :5]
    wrong = (on[row, peer] & live[:, :, None], yaw[row, peer])
    shift = np.arange(8)
    idx = (shift + np.arange(5)[:, None]) % 4 + 4 * (shift // 4)
    mixed = tuple(np.take_along_axis(v, idx[None], 2) for v in [on, yaw])
    variants = dict(full=(on, yaw), mirror=(on, yaw + 180), delay=mixed, wrong=wrong, old=(stale, old))
    variants["coarse"] = signals(b, raw, q, t, x[:, 2, :, 3], 90)
    score = {k: np.zeros((n, 2, 2, 5)) for k in variants}
    for name, ix in m.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        kit = list(sites(name, tree.data, meta["de_" + name]))
        ids = np.unique(np.floor(tree.data / [180, 180, 120]), axis=0, return_index=True)[1]
        nodes = tree.data[ids]
        values = []
        ok = ix[np.isfinite(plant[ix]).all(1)]
        gap = []
        for site, g in enumerate(kit):
            dist[ix, site] = routes(tree, adj, g, x[ix, :, :, :3])[0][..., 0]
            center[ix, site] = tree.data[g].mean(0)
            values.append(np.exp(-routes(tree, adj, g, nodes)[0][:, 0] / 700))
            gap.append(cKDTree(tree.data[g]).query(plant[ok, 1:])[0])
        zone[ok] = np.stack(gap, 1).argmin(1)
        for step in range(0, len(ix), 64):
            sel = ix[step : step + 64]
            for k, (heard, theta) in variants.items():
                score[k][sel] = arcs(nodes, np.stack(values, 1), x[sel, 2, :, :3], heard[sel], theta[sel])
    assert ((zone >= 0) == np.isfinite(b["plant"][q["ids"]])).all()
    return dist, center, zone, variants, score


def targets(q, x, dist, b, fall, zone, raw):
    idx = q["ids"]
    tick = q["clock"]
    r = q["r"]
    live = q["valid"]
    t = b["plant"][idx] - tick
    end = b["remaining"][idx] - q["age"]
    assert (t > 0).all() and (end > 0).all()
    horizon = 4 * TICK - q["age"]
    early = t <= horizon
    done = (end <= horizon) & ~early
    active = ~(early | done)
    at = np.arange(2) == zone[:, None]
    plant = at & (t[:, None] <= 20 * TICK)
    area = dist[:, :, 2]
    home = area.argmin(1)
    pos = x[:, 2]
    future = x[:, 3]
    present = (future[:, :, 5] > 0) & live
    valid = present[:, None] & active[:, None, None]
    coverage = ((dist[:, :, 3] <= 750) & valid).any(2)
    move = norm(pos[:, :, :3] - future[:, :, :3])
    gain = area - dist[:, :, 3]
    sane = (abs(gain) <= np.minimum(1500, 2 * move + 100)[:, None]).all(1)
    offsite = home[:, None, :] != np.arange(2)[None, :, None]
    reserve = (np.arange(5) != q["v"][:, None] % 5) & live
    transfer = (reserve & sane & (move >= 300))[:, None] & offsite & (gain > 300) & (gain - gain[:, ::-1] > 350) & valid
    moved = transfer.any(2)
    # Mutually exclusive site-specific branch labels.
    instant = early[:, None] & at
    other = early[:, None] & ~at
    same = np.broadcast_to(done[:, None], at.shape)
    hold = ~moved & coverage
    vacant = active[:, None] & ~coverage & ~moved
    status = np.stack([instant, other, same, hold, vacant, moved], 2)
    assert (status.sum(2) == 1).all()
    pick = np.where(live[:, None], area, np.inf).argmin(2) + 5
    lag = fall[r[:, None], pick] - tick[:, None]
    rr, tt, src, dst, gun, kind, amount = raw.astype("i8").T
    combat = (kind == 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (amount > 0) & (src // 5 != dst // 5)
    clock = (r[:, None] * 10 + pick) * 10**7 + tick[:, None]
    battle = np.sort(np.concatenate([((rr * 10 + j) * 10**7 + tt)[combat] for j in [src, dst]]))
    delay = np.r_[battle, 10**16][np.searchsorted(battle, clock + 1)] - clock
    assert (lag > 0).all()
    ctwin = q["win"].astype(bool)
    y = dict(
        plant=plant,
        late=plant & (t[:, None] >= 320),
        rotate=moved,
        joint=moved & plant,
        hold=coverage,
        vacant=active[:, None] & ~coverage,
        loss=lag <= horizon,
        fight=delay <= horizon,
        win=np.broadcast_to(ctwin[:, None], plant.shape),
    )
    q.update(status=status, lead=t, zone=zone, anchor=pick, movers=transfer, end=end)
    assert not (moved & early[:, None]).any()
    assert not (plant & ~instant & ~active[:, None]).any()
    return y


def data(dataset, age):
    d, z, b, raw, fall = dataset
    use = (z["age"] == age) & (z["side"] == 1) & (z["tick"] + age < b["plant"][z["ids"]])
    q = {k: z[k][use] for k in ["ids", "r", "tick", "screen", "v", "win"]}
    ticks = np.array([age - 32, age - 16, age, 256])
    loc = np.searchsorted(b["off"], ticks)
    np.testing.assert_array_equal(b["off"][loc], ticks)
    x = b["x"][q["ids"][:, None], loc, 5:]
    valid = x[:, 2, :, 5] > 0
    assert (valid.sum(1) >= 2).all()
    np.testing.assert_array_equal(valid, fall[q["r"], 5:] > (q["tick"] + age)[:, None])
    assert (q["v"] >= 5).all()
    np.testing.assert_array_equal(q["win"], d.win.to_numpy()[q["r"]] == 0)
    q.update(age=age, valid=valid, clock=q["tick"] + age)
    dist, center, zone, variants, score = map_info(d, age, q, b, raw, x)
    y = targets(q, x, dist, b, fall, zone, raw)
    tick = q["clock"]
    r = q["r"]
    v = q["v"] - 5
    i = np.arange(len(tick))
    own = np.arange(5) == v[:, None]
    # Restrict model inputs to poses at or before the read.
    x = x[:, :3].astype(float)
    dist = dist[:, :, :3]
    now = x[:, 2]
    far = dist[:, :, 2]
    near = np.exp(-far / 800) * valid[:, None]
    home = (far.argmin(1)[:, None] == np.arange(2)[None, :, None]) & valid[:, None]
    reserve = valid & ~own
    n = valid.sum(1)
    nt = (fall[r, :5] > tick[:, None]).sum(1)
    sent = raw[(raw[:, 5] == 2) & (raw[:, 2] >= 5) & (raw[:, 4] == 1)]
    shots = np.sort((sent[:, 0] * 10 + sent[:, 2]) * 10**7 + sent[:, 1])
    mark = (r[:, None] * 10 + np.arange(5, 10)) * 10**7 + tick[:, None]
    fired = np.searchsorted(shots, mark + 1) - np.searchsorted(shots, mark - 31)
    hp = now[:, :, 5] / 100
    gear = now[:, :, 7] / 5000
    injury = (x[:, 0, :, 5] - now[:, :, 5]) / 100
    screen = q["screen"] & valid
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    clock = (tick - b["start"][q["ids"]]) / 64
    state = np.c_[
        np.ones(len(r)),
        clock / 100,
        np.exp((clock - 115) / 20),
        clock > 80,
        clock > 100,
        nt,
        n,
        nt - n,
        nt == 1,
        n == 2,
        (hp * valid).sum(1),
        (gear * valid).sum(1),
        hp[i, v],
        gear[i, v],
        injury[i, v],
        (screen & valid).sum(1),
        fired[i, v] / 5,
        screen[i, v],
    ]

    def totals(*vs):
        return np.stack([np.sum(v * valid, 1) for v in vs], -1)

    foot = angle(center[:, :, None, :2] - now[:, None, :, :2])
    face = cosine(foot - now[:, None, :, 3])

    def spatial(*vs):
        cols = []
        for a in vs:
            v = a[:, None] if a.ndim == 2 else a
            cols.extend([(near * v).sum(2), (home * v).sum(2)])
        return np.stack(cols, 2)

    def sides(v):
        return np.concatenate([v, v[:, ::-1]], 2)

    def team(v):
        return np.broadcast_to(v[:, None], (len(v), 2, v.shape[1]))

    current = np.stack(
        [
            near.max(2),
            near.sum(2),
            home.sum(2),
            far[i, :, v].clip(max=5000) / 2000,
            near[i, :, v],
            home[i, :, v],
            (near * reserve[:, None]).max(2),
            face[i, :, v],
            (near * face).sum(2),
        ],
        2,
    )
    base = np.concatenate([team(state), sides(current), sides(spatial(hp, gear, ready, screen, injury, fired / 5))], 2)

    def direction(last, prior):
        travel = x[:, last, :, :2] - x[:, prior, :, :2]
        speed = norm(travel) / 64
        heading = angle(travel)
        approach = speed[:, None] * cosine(foot - heading[:, None])
        gain = ((dist[:, :, prior] - dist[:, :, last]) / 100).clip(-2, 2)
        return spatial(approach, gain, speed, cosine(x[:, last, :, 3] - x[:, prior, :, 3]))

    movement = sides(direction(2, 1))
    pre = sides(direction(1, 0))

    def event(k):
        on = variants[k][0].reshape(len(i), 5, 2, 4)
        s, g = on.any(3).transpose(2, 0, 1)
        a, b = on.mean(3).transpose(2, 0, 1)
        pooled = np.c_[totals(s, g, a, b), a[i, v], b[i, v]]
        return team(pooled), sides(spatial(s, g, a, b))

    def aim(k, which=None, single=False):
        a = score[k]
        if which is not None:
            a = a[:, :, which]
        if single:
            a = a[..., :2]
        return sides(a.reshape(len(i), 2, -1))

    def cat(*vs):
        a = np.concatenate(vs, -1)
        assert np.isfinite(a).all()
        return a.reshape(len(i) * 2, -1)

    posed = cat(base, movement)
    pooled, local = event("full")
    details = (base, movement, pooled, local)
    full = cat(*details, aim("full"))
    forms = dict(
        plain=posed,
        pooled=cat(base, movement, pooled),
        counts=cat(*details),
        full=full,
        single=cat(*details, aim("full", single=True)),
        mirror=cat(*details, aim("mirror")),
        delay=cat(*details, aim("delay")),
        rewind=cat(base, pre, pooled, local, aim("full")),
        step=cat(*details, aim("full", 0)),
        gun=cat(*details, aim("full", 1)),
    )
    for k in ("wrong", "old", "coarse"):
        forms[k] = cat(base, movement, *event(k), aim(k))
    q.update(
        clock=tick,
        sites=home.sum(2),
        contacts=screen.sum(1),
        reports=variants["full"][0].reshape(-1, 5, 2, 4).any(3).sum(1),
        near=near.max(2),
    )
    print("data", age, len(i), len(np.unique(r)), {k: int(a.sum()) for k, a in y.items()}, flush=True)
    return q, y, forms


def logit(d, t, y, forms, p):
    from irokocue16 import logistic
    from scipy.special import expit

    n = len(t["r"])
    g, panel = folds(d, t["r"])
    actual = y["plant"].any(1)
    won = t["win"]
    first_site = y["plant"][:, 0]
    for k in ("full", "counts", "coarse", "wrong"):
        x = forms[k].reshape(n, 2, -1)
        # Keep one feature per left-right pair and keep the shared columns once.
        assert x.shape[2] == (98 if k == "counts" else 118)
        static = x[:, 0, np.r_[1:18, 76:82]]
        side = x[:, :, np.r_[18:27, 36:48, 60:68, 82:90, 98 : min(108, x.shape[2])]]
        gap = side[:, 0] - side[:, 1]
        mean = side.mean(1)
        pooled = np.c_[static, mean, abs(gap)]
        for s, cv in panel.items():
            if k in ("coarse", "wrong") and s != "strict":
                continue
            event = np.zeros(n)
            ct = np.zeros(n)
            one = np.zeros(n)
            for a, b in cv:
                tr = a[g]
                te = b[g]
                u = pooled[tr]
                inputs = np.c_[np.ones(n), ((pooled - u.mean(0)) / u.std(0).clip(0.05)).clip(-5, 5)]
                event[te] = expit(inputs[te] @ logistic(inputs[tr], actual[tr], penalty=100))
                if k in ("full", "counts"):
                    ct[te] = expit(inputs[te] @ logistic(inputs[tr], won[tr], penalty=100))
                loc = tr & actual
                den = np.sqrt((gap[loc] ** 2).mean(0)).clip(0.05)
                feat = (gap / den).clip(-5, 5)
                learn = np.c_[np.ones(2 * loc.sum()), np.vstack([feat[loc], -feat[loc]])]
                beta = logistic(learn, np.r_[first_site[loc], ~first_site[loc]], penalty=100)
                one[te] = expit(feat[te] @ beta[1:])
            name = k + "_log"
            p[s][name] = dict(plant=event[:, None] * np.c_[one, 1 - one])
            if k in ("full", "counts"):
                p[s][name]["win"] = np.repeat(ct[:, None], 2, axis=1)
    for bank in p.values():
        full = bank["full_log"]["plant"]
        count = bank["counts_log"]["plant"]
        bank["log_choice"] = dict(plant=count.sum(1, keepdims=True) * full / full.sum(1, keepdims=True))


def unit(x):
    a = x.clip(0, 1)
    return a / a.sum(1, keepdims=True).clip(1.0)


def share(x):
    a = x.clip(0.005, 1)
    return a / a.sum(1, keepdims=True)


def fit(d, t, y, forms):
    n = len(t["r"])
    g, panel = folds(d, np.repeat(t["r"], 2))
    all_rows = np.ones(2 * n, bool)
    planted = np.repeat(y["plant"].any(1), 2)
    truth = np.column_stack([a.ravel() for a in y.values()]).astype(float)
    status = t["status"].reshape(-1, 6)
    val = truth[:, [0, len(y) - 1]]
    forecasts = {s: {} for s in panel}
    for key, x in forms.items():
        cv = panel if key in ("full", "counts", "wrong", "single") else {"strict": panel["strict"]}
        pred = ridge(x, np.c_[truth, planted, status], all_rows, g, cv, 40, True)
        chosen = ridge(x, val[:, :1], planted, g, cv, 40, True)
        stage = key in ("full", "counts", "wrong")
        if stage:
            continuing = [ridge(x, val, status[:, m], g, cv, 60, True) for m in (3, 4, 5)]
            initial = [ridge(x, val[:, 1:], status[:, m], g, cv, 60, True) for m in (0, 1, 2)]
            conditional = [
                ridge(x, val[:, 1:], mask, g, cv, 60, True)
                for mask in [val[:, 0] > 0, planted & (val[:, 0] == 0), ~planted]
            ]
        for s, raw in pred.items():
            est = raw.reshape(n, 2, -1)
            bank = forecasts[s]
            cur = {task: est[:, :, k].clip(0, 1) for k, task in enumerate(y)}
            for task in ("plant", "late", "joint"):
                cur[task] = unit(cur[task])
            bank[key] = cur
            p = est[:, :, len(y)].mean(1, keepdims=True).clip(0, 1)
            site = share(chosen[s].reshape(n, 2))
            bank[key + "_split"] = dict(plant=p * site)
            if key == "full":
                bank["site_shares"] = site
            if not stage:
                continue
            prob = share(raw[:, -6:])
            plant = prob[:, 0].copy()
            win = sum(model[s][:, 0].clip(0, 1) * prob[:, i] for i, model in enumerate(initial))
            for i, model in enumerate(continuing):
                plant += model[s][:, 0].clip(0, 1) * prob[:, i + 3]
                win += model[s][:, 1].clip(0, 1) * prob[:, i + 3]
            bank[key + "_stage"] = dict(plant=unit(plant.reshape(n, 2)), win=win.reshape(n, 2))
            weights = (p * site, p * site[:, ::-1], 1 - p)
            target = sum(a[s].reshape(n, 2).clip(0, 1) * w for a, w in zip(conditional, weights, strict=True))
            bank[key + "_objective"] = dict(win=target)
    for p in forecasts.values():
        assigned = p.pop("site_shares")
        p["same"] = dict(plant=p["counts_split"]["plant"].sum(1, keepdims=True) * assigned)
        for values in p.values():
            if "plant" in values:
                assert (values["plant"].sum(1) <= 1.000001).all()
            if "win" in values:
                values["win"] = np.broadcast_to(values["win"].mean(1, keepdims=True), (n, 2))
    logit(d, t, y, forms, forecasts)
    return forecasts


def errors(y, p, task):
    gap = p[task] - y[task]
    if task in ("plant", "late", "joint"):
        return (gap**2).sum(1) + gap.sum(1) ** 2
    return (gap**2).mean(1)


def evaluate(rows, d, t, y, bank):
    r = t["r"]
    k = first(r, t["clock"], np.zeros(len(r)), r >= 0)
    for s, p in bank.items():
        for scope, ix in [("all", np.arange(len(r))), ("first", k)]:
            ci = bootstrap(d, r[ix])
            for task in y:
                pairs = [("full", name) for name in ["counts", "single", "wrong"]]
                if s == "strict" and scope == "all":
                    pairs.extend(
                        ("full", name)
                        for name in ("coarse", "plain", "pooled", "mirror", "old", "delay", "step", "gun", "rewind")
                    )
                    pairs.extend([("step", "counts"), ("gun", "counts"), ("counts", "pooled"), ("pooled", "plain")])
                if task == "plant":
                    if s == "strict":
                        pairs.extend([("full_log", "coarse_log"), ("full_log", "wrong_log")])
                    pairs.extend(
                        [
                            ("full_log", "counts_log"),
                            ("log_choice", "counts_log"),
                            ("full_log", "full_stage"),
                            ("full_log", "full"),
                        ]
                    )
                    pairs.extend(
                        [
                            ("full_split", "counts_split"),
                            ("full_split", "full"),
                            ("same", "counts_split"),
                            ("full_split", "wrong_split"),
                            ("full_stage", "full"),
                            ("full_stage", "full_split"),
                            ("full_stage", "counts_stage"),
                            ("full_stage", "wrong_stage"),
                        ]
                    )
                if task == "win":
                    pairs.extend([("full_log", "counts_log"), ("full_log", "full")])
                    pairs.extend(
                        [
                            ("full_objective", "full"),
                            ("full_stage", "full"),
                            ("full_stage", "counts_stage"),
                            ("full_objective", "counts_objective"),
                        ]
                    )
                for model, ref in pairs:
                    err = errors(y, p[model], task)[ix]
                    cost = errors(y, p[ref], task)[ix]
                    factor = 2 if task in ("plant", "joint", "late") else 1
                    rows.append(
                        dict(
                            age=t["age"],
                            split=s,
                            scope=scope,
                            target=task,
                            model=model,
                            ref=ref,
                            n=len(ix),
                            brier=err.mean(),
                            base=cost.mean(),
                            pred=factor * p[model][task][ix].mean(),
                            rate=factor * y[task][ix].mean(),
                            **ci(cost - err),
                        )
                    )
            for model in [
                "full_log",
                "counts_log",
                "full",
                "counts",
                "full_stage",
                "full_split",
                "counts_split",
                "wrong_split",
            ]:
                p0 = p[model]["plant"][ix]
                y0 = y["plant"][ix]
                positive = y0.any(1)
                acc = y0[np.arange(len(ix)), p0.argmax(1)]
                acc = np.where(p0[:, 0] == p0[:, 1], 0.5 * positive, acc)
                rows.append(
                    dict(
                        age=t["age"],
                        split=s,
                        scope=scope,
                        target="which",
                        model=model,
                        n=len(ix),
                        hits=positive.sum(),
                        rate=acc.sum() / positive.sum(),
                        brier=((p0.sum(1) - positive) ** 2).mean(),
                        pred=p0.sum(1).mean(),
                    )
                )


def calls(rows, d, t, y, p):
    r = t["r"]
    clock = t["clock"]
    total = len(np.unique(r))

    def emit(key, task, cuts):
        u = p[key][task]
        for cut in cuts:
            hit = first(np.repeat(r, 2), np.repeat(clock, 2), u.ravel(), u.ravel() >= cut)
            if not len(hit):
                continue
            w, j = hit // 2, hit % 2
            ok = y[task][w, j]
            good = w[ok]
            lag = t["lead"][good]
            count = y["plant"][w, j].sum()
            rows.append(
                dict(
                    age=t["age"],
                    split="strict",
                    scope="calls",
                    target=task,
                    model=key,
                    n=len(w),
                    hits=len(good),
                    miss=len(w) - len(good),
                    pred=u[w, j].mean(),
                    rate=ok.mean(),
                    cut=cut,
                    coverage=len(w) / total,
                    rounds=total,
                    lead=np.median(lag) / TICK if len(lag) and task in ("plant", "late", "joint") else None,
                    five=(lag >= 320).sum() if task in ("plant", "late", "joint") else None,
                    ten=(lag >= 640).sum() if task in ("plant", "late", "joint") else None,
                    rotated=y["rotate"][w, j].sum(),
                    both=y["joint"][w, j].sum(),
                    plant=count,
                    other=y["plant"][w, 1 - j].sum(),
                    win=y["win"][w, j].sum(),
                )
            )
            if t["age"] == 0 and key in ("full_log", "full_split") and task == "plant" and cut == 0.4:
                ctrl = "counts_log" if key == "full_log" else "counts_split"
                diff = u[w, j] - p[ctrl][task][w, j]
                for pos in [True, False]:
                    pick = np.flatnonzero(ok == pos)
                    order = np.argsort(
                        -(
                            diff[pick]
                            + 0.06 * (t["reports"][w[pick], 0] > 0)
                            + 0.05 * y["rotate"][w[pick], j[pick]]
                            + 0.04 * (t["lead"][w[pick]] >= 320)
                        )
                    )
                    for a in pick[order[:4]]:
                        i = w[a]
                        k = j[a]
                        ar = d.iloc[r[i]]
                        print(
                            "example",
                            key,
                            pos,
                            ar.demo,
                            ar["round"],
                            int(clock[i]),
                            "victim",
                            t["v"][i] - 4,
                            "warn",
                            k + 1,
                            round(u[i, k], 3),
                            round(p[ctrl][task][i, k], 3),
                            "steps,gun",
                            t["reports"][i],
                            "screen",
                            t["contacts"][i],
                            "defenders",
                            t["sites"][i],
                            "movers",
                            np.where(t["movers"][i, k])[0] + 1,
                            "lead",
                            t["lead"][i] / 64,
                            "actual",
                            t["zone"][i] + 1,
                            "end",
                            t["end"][i] / 64,
                            "CT won",
                            int(y["win"][i, k]),
                            flush=True,
                        )

    for k in ("full_log", "counts_log", "full", "full_split", "full_stage", "counts_split", "wrong_split"):
        emit(k, "plant", [0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.6])
        risk = p[k]["plant"].max(1)
        pick = p[k]["plant"].argmax(1)
        for a, b in zip([0, 0.10, 0.20, 0.30, 0.40, 0.50], [0.10, 0.20, 0.30, 0.40, 0.50, 1.01], strict=True):
            idx = np.flatnonzero((risk >= a) & (risk < b))
            if not len(idx):
                continue
            rows.append(
                dict(
                    age=t["age"],
                    split="strict",
                    scope="peak",
                    target="plant",
                    model=k,
                    cut=a,
                    n=len(idx),
                    pred=risk[idx].mean(),
                    rate=y["plant"][idx, pick[idx]].mean(),
                )
            )
    for k in ("full", "counts"):
        emit(k, "rotate", [0.35, 0.45, 0.55, 0.65, 0.75])
        emit(k, "joint", [0.15, 0.2, 0.25, 0.3])
        emit(k, "late", [0.3, 0.4, 0.5])


def main():
    ds = load()
    d = ds[0]
    rows = []
    for age in (0, 32):
        t, y, forms = data(ds, age)
        p = fit(d, t, y, forms)
        evaluate(rows, d, t, y, p)
        calls(rows, d, t, y, p["strict"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "orpimentview.csv", index=False, float_format="%.9f")
    mask = (df.age == 0) & (df.split == "strict") & (df.scope == "all") & (df.target == "plant")
    print(df.loc[mask, ["target", "model", "ref", "n", "brier", "base", "gain", "low", "high"]].to_string(index=False))


if __name__ == "__main__":
    main()
