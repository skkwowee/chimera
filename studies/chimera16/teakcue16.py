"""Teak. Does the age of this smoke warn of a coming firefight?

Primary fixed before scoring. Use regular preplant development pauses,
one row per unordered living T-CT pair, with at least one unflashed
in-view direction clear in the static wall proxy but crossing smoke.
Exactly one distinct active detonation may cross either direction's
eye-to-torso segment. Any positive opposing firearm damage between the
pair within 1..192 ticks counts. Include short rounds, later plants and
other fights. Weight pair-clocks equally. Primary comparison on strict
held folds adds a single ramp clip((age-15)/3,0,1) to a logistic model
including current geometry, aim, motion, recent fire and a <1s buildup
flag. Smokeage16 had found higher one-second damage on core directed
lines older than 18s. The ramp marks smokes that would reach that age
within three seconds. It is neither an observed expiry nor a claim that
the smoke thins on an exact tick.

Both current and previous geometry are estimates. Wall clearance uses
sampled body rays and a nominal viewport. A crossing uses a geometric
ellipsoid, ignoring clipping, temporary holes and rendering. Flash time
remaining is estimated from reports. None proves what a player saw.

Eligibility is evaluated with only information available at the clock.
All active centers are reconstructed from detonation and expiry events
observed so far, capped at 23s. Fit one standardized logistic model per
development fold with C=.1. Strict holds out the event, both teams and
map. The four refit panels overlap. Early starts its ramp at 10s, Late at
18s. Wrong uses the nearest other active smoke to the pair midpoint or
zero if absent. All models know the number of active smokes. First
uses the first eligible pair in round, ordered by clock then slots.
Double_cross requires both eye-to-torso directions to pass through smoke.
No_look excludes any potential view between these players at the current
or preceding four sampled poses. Quiet requires neither player firing
in the preceding 128 ticks including cutoff.

Alerts select the largest eligible probability at the first qualifying
clock in each round. Shared compares the top pair of each model at the
same first clock reaching 50% by either. Timely requires first damage in
ticks 64..192. Clean_lead additionally requires no other pair's firearm
damage up to and including that tick. Earlier_other includes other hits
on missed calls. First_actor predicts the player closer to aiming at the
opponent torso, evaluated only on uniquely ordered hits. An angular tie
earns half. This retrospective analysis does not forecast whether a hit
will occur.

Secondary analysis trains directly for timely, scoring earlier hits
as misses. Band adds indicators for 18..<20 and >=20 seconds in place
of the ramp. These boundaries follow inspection of age-stratified lead.
Volume50 sets a threshold from the 50th highest round maximum within
each test panel, for a retrospective comparison only.

Positive gains reduce Brier or improve rates for actor and selection
comparisons. Paired intervals resample whole series at fixed forecasts
and exclude selection or refitting uncertainty. Predictions, event
times and player states in the local archive are for spectator review
only. The archive uses zero-based roster slots, first T then CT. Times
and damage have two columns T→CT and CT→T. The latter counts reported
HP damage at the respective first ticks. Lead, times, other_hit and
deaths are relative ticks with 999 denoting no event through tick 192.
Win, future events and round time remaining are reveal-only metadata.
"""

import numpy as np
import pandas as pd
from ebonycue16 import events
from history16 import OUT, development
from islegrid16 import SPLITS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tidetail16 import intervals


def crossing(x, centers):
    eye = x[..., :3].astype(float)
    torso = eye.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    torso[:, :, 2] += 45 - 14 * x[:, :, 11]
    scale = np.array([144, 144, 100])
    center = centers[:, None, None, :] + [0, 0, 60]
    vector = (torso[:, None] - eye[:, :, None]) / scale
    offset = (center - eye[:, :, None]) / scale
    t = ((offset * vector).sum(3) / (vector**2).sum(3).clip(1e-12)).clip(0, 1)
    gap = np.linalg.norm(offset - t[..., None] * vector, axis=-1)
    live = x[:, :, 5] > 0
    yes = (gap <= 1) & live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    return yes, gap, t


def read():
    d, h = development()[:2]
    with np.load(OUT / "islegrid-local.npz") as f:
        r = f["r"]
        flags = {s: (f[s + "_train"], f[s + "_test"]) for s in SPLITS}
    frame = d.iloc[r].reset_index(drop=True)
    live = h[r, -1, :, 5] > 0
    assert not h[r, -1, :, 13].any()
    with np.load(OUT / "pastview-local.npz") as f:
        smoke = f["smoke"][r, -1]
        viewport = f["view"][r, -1]
        notblind = f["flash"][r, -1] <= 0
        view = f["possible"][r, -5:]
        possible = view[:, -1]
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1]
    potential = wall.any(3) & viewport & notblind[:, :, None]
    np.testing.assert_array_equal(potential & ~smoke, possible)
    assert (live <= (h[r, -3, :, 5] > 0)).all()
    e = events(frame)
    e = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    ix = e[:, 0].astype(int)
    order = np.argsort(ix, kind="stable")
    ix = ix[order]
    e = e[order]
    n = len(r)
    counts = np.bincount(ix, minlength=n)
    every = np.zeros((n, 10, 10), bool)
    num = np.zeros((n, 5, 5), int)
    crosses = []
    for start in range(0, len(ix), 2048):
        sel = np.arange(start, min(len(ix), start + 2048))
        pos = ix[sel]
        mask, gap, along = crossing(h[r[pos], -1], e[sel, 3:6])
        np.logical_or.at(every, pos, mask)
        both = mask[:, :5, 5:] | mask[:, 5:, :5].transpose(0, 2, 1)
        a, b, c = np.where(both)
        c += 5
        np.add.at(num, pos, both)
        crosses.append(np.c_[sel[a], b, c, gap[a, b, c], gap[a, c, b], along[a, b, c], along[a, c, b]])
    np.testing.assert_array_equal(every, smoke)
    data = np.concatenate(crosses)
    which, i, j = data[:, :3].astype(int).T
    k = ix[which]
    q = r[k]
    clear = potential & smoke
    keep = (num[k, i, j - 5] == 1) & (clear[k, i, j] | clear[k, j, i])
    which, k, q, i, j = (v[keep] for v in (which, k, q, i, j))
    g = data[keep, 3:]
    assert np.unique(100 * k + 10 * i + j).size == len(k)
    assert live[k, i].all() and live[k, j].all()
    # Independently enumerate the potential pairs in the original cache.
    pair = clear[:, :5, 5:] | clear[:, 5:, :5].transpose(0, 2, 1)
    assert (pair & (num == 1)).sum() == len(k)
    age = e[which, 1]
    center = e[which, 3:6]
    sides = e[which, 2] == 2
    # Placebo: nearest other center to the midpoint of the same pair.
    # If no alternative exists, give it zero ramp. Flag availability
    # in all models using the known number of active smokes.
    a = np.searchsorted(ix, k)
    options = a[:, None] + np.arange(counts.max())
    available = (options - a[:, None] < counts[k, None]) & (options != which[:, None])
    options = np.minimum(options, len(e) - 1)
    middle = (h[q, -1, i, :3] + h[q, -1, j, :3]) / 2
    distance = np.linalg.norm(e[options, 3:6] - middle[:, None], axis=2)
    closest = options[np.arange(len(q)), np.where(available, distance, np.inf).argmin(1)]
    alt = available.any(1)
    assert (which[alt] != closest[alt]).all() and (ix[closest[alt]] == k[alt]).all()
    wrong_age = np.where(alt, e[closest, 1], 0)
    # Features canonicalized to the same T/CT order regardless of visibility.
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        link = i * 5 + j - 5
        back = j * 5 + i
        state = f["state"][k, link]
        cue = f["cue"][k, link]
        projected = f["forward"][k, link]
        reverse = f["forward"][k, back]
    current = np.stack((h[q, -1, i, :3], h[q, -1, j, :3]), axis=1)
    prior = np.stack((h[q, -2, i, :3], h[q, -2, j, :3]), axis=1)

    def dist(x):
        return np.linalg.norm(x - center[:, None, :], axis=-1)

    near = dist(current)
    motion = (dist(prior) - near).clip(-150, 150)
    pair_length = np.linalg.norm(current[:, 0] - current[:, 1], axis=1)
    old_length = np.linalg.norm(prior[:, 0] - prior[:, 1], axis=1)
    game = frame.iloc[k].reset_index(drop=True)
    sec = game.seconds.to_numpy()
    group = live[k].reshape(-1, 2, 5).sum(2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][q].sum(1)
    shots = np.stack([fire[np.arange(len(k)), p] for p in (i, j)], 1)
    rich = np.c_[
        state[:, :26],
        cue[:, :10],
        sec,
        sec**2,
        group,
        counts[k],
        alt,
        g,
        near,
        near < 160,
        motion,
        pair_length,
        (old_length - pair_length).clip(-300, 300),
        sides,
        wall[k, i, j].mean(1),
        wall[k, j, i].mean(1),
        clear[k, i, j],
        clear[k, j, i],
        smoke[k, j, i],
        projected[:, :2],
        reverse[:, :2],
        np.log1p(shots),
    ]
    assert np.isfinite(rich).all()
    # Labels never select a clock or enter the feature matrix.
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    times = np.stack([gun[q, i, j, 0], gun[q, j, i, 0]], axis=1)
    times = np.where(times > 0, times, 999)
    tick = times.min(1)
    fired = shots.sum(1) > 0
    double = smoke[k, i, j] & smoke[k, j, i]
    no_look = ~(view[k, :, i, j].any(1) | view[k, :, j, i].any(1))
    return dict(
        double=double,
        no_look=no_look,
        frame=game,
        r=q,
        k=k,
        i=i,
        j=j,
        age=age,
        wrong_age=wrong_age,
        alt=alt,
        xyz=center,
        pose=h[q, -1],
        x=rich,
        times=times,
        tick=tick,
        flags=flags,
        owner=sides,
        clear=np.c_[clear[k, i, j], clear[k, j, i]],
        fired=fired,
    )


def design(z):
    x = z["x"]
    age = z["age"]
    build = age < 1
    fade = np.clip((age - 15) / 3, 0, 1)
    wrong = np.clip((z["wrong_age"] - 15) / 3, 0, 1)
    early = np.clip((age - 10) / 3, 0, 1)
    late = np.clip((age - 18) / 3, 0, 1)
    return dict(
        static=x,
        build=np.c_[x, build],
        fade=np.c_[x, build, fade],
        early=np.c_[x, build, early],
        late=np.c_[x, build, late],
        wrong=np.c_[x, build, wrong],
        linear=np.c_[x, build, age],
        linear_fade=np.c_[x, build, age, fade],
    )


def predict(z, s, matrices, y=None):
    frame = z["frame"]
    k = z["k"]
    tr, te = z["flags"][s]
    test = te[:, k].any(0)
    assert (te[:, k].sum(0) <= 1).all()
    result = {key: np.full(len(k), np.nan) for key in matrices}
    slopes = np.zeros(len(k))
    if y is None:
        y = z["tick"] <= 192
    for a, b in zip(tr, te, strict=True):
        fit = a[k]
        check = b[k]
        if not check.any():
            continue
        assert not np.intersect1d(frame.series[fit], frame.series[check]).size
        if s == "strict":
            for field in ("event", "map"):
                assert not np.intersect1d(frame[field][fit], frame[field][check]).size

            def names(x):
                return set("|".join(frame.pair[x].unique()).split("|"))

            assert not names(fit) & names(check)
        for key, x in matrices.items():
            scale = StandardScaler()
            model = LogisticRegression(C=0.1, max_iter=350, tol=1e-6)
            model.fit(scale.fit_transform(x[fit]), y[fit])
            assert model.n_iter_.max() < 350
            result[key][check] = model.predict_proba(scale.transform(x[check]))[:, 1]
            if key == "fade":
                slopes[check] = model.coef_[0, -1] / scale.scale_[-1]
    for p in result.values():
        np.testing.assert_array_equal(np.isfinite(p), test)
    return test, result, slopes


def select(z, p, eligible, threshold=0.5):
    """First qualifying round clock, highest pair score, smallest slots."""
    f = z["frame"]
    group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    ok = np.flatnonzero(eligible & (p >= threshold))
    order = np.lexsort((z["j"][ok], z["i"][ok], -p[ok], f.seconds.to_numpy()[ok], group[ok]))
    cand = ok[order]
    chosen = cand[np.unique(group[cand], return_index=True)[1]]
    mask = np.zeros(len(p), bool)
    mask[chosen] = True
    return mask


def reveal(z):
    with np.load(OUT / "estuarygrid-local.npz") as f:
        k = z["k"]
        np.testing.assert_array_equal(f["row"][k], z["r"])
        first = f["r"][k]
        tick = f["tick"][k]
        end = f["remaining"][k]
        deaths = f["died"][k]
        raw = f["killer"][k]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    # Confirm every label separately against the absolute event tape.
    death = np.full_like(deaths, 999)
    who = np.full_like(death, -1)
    gun = np.zeros_like(death, bool)
    when = np.full((len(tick), 2), 999, int)
    damage = np.zeros_like(when)
    other = np.full(len(tick), 999)
    for h in range(len(first)):
        a, b = np.searchsorted(log[:, 0], [first[h], first[h] + 1])
        _, clock, src, dst, fired, kind, dmg = log[a:b].T
        lag = clock - tick[h]
        future = (lag > 0) & (lag <= 192)
        assert np.all(lag[future] <= end[h])
        loss = future & (kind == 1) & (dst >= 0)
        death[h, dst[loss]] = lag[loss]
        who[h, dst[loss]] = src[loss]
        gun[h, dst[loss]] = fired[loss]
        i, j = z["i"][h], z["j"][h]
        hit = future & (kind == 0) & (fired == 1) & (dmg > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        for t, (u, v) in enumerate([(i, j), (j, i)]):
            link = hit & (src == u) & (dst == v)
            if link.any():
                when[h, t] = lag[link].min()
                damage[h, t] = dmg[link & (lag == when[h, t])].sum()
            hit = hit & ~link
        if hit.any():
            other[h] = lag[hit].min()
    np.testing.assert_array_equal(when, np.where(z["times"] <= 192, z["times"], 999))
    np.testing.assert_array_equal(death, np.where(deaths <= 192, deaths, 999))
    assert np.all((raw == who)[(death <= 192) & gun & (raw >= 0)])
    f = z["frame"]
    aux = {key: f[key].to_numpy(dtype=str) for key in ("demo", "event", "map", "pair")}
    aux.update({key: f[key].to_numpy(dtype=int) for key in ("series", "round", "seconds", "win")})
    lead = when.min(1)
    aux.update(
        tick=tick,
        remaining=end,
        times=when,
        damage=damage,
        lead=lead,
        other_hit=other,
        hit=lead <= 192,
        deaths=death,
        killer=who,
        gun=gun,
        x=z["pose"],
        owner=np.where(z["owner"], 2, 3),
    )
    aux.update({key: z[key] for key in ("r", "k", "i", "j", "xyz", "age", "clear", "fired")})
    return aux


def archive(z, aux, bank):
    alert = select(z, bank["fade"], np.ones(len(z["k"]), bool))
    np.savez(OUT / "teakcue-local.npz", **aux, **bank, alert=alert)
    print("Fade 50% calls", alert.sum(), aux["hit"][alert].sum())


def stats(frame, delta):
    if frame.series.nunique() < 2:
        return {}
    ci = intervals(frame, np.ones(len(frame)) / len(frame), delta[:, None])
    return {k: x[0] for k, x in ci.items()}


def losses(z, aux, s, test, bank, coef, rows):
    frame = z["frame"]
    y = aux["hit"]

    def report(scope, m, comparisons, task="probability"):
        m = m & test
        if not m.any():
            return
        d = frame.iloc[m]
        for ref, key in comparisons:
            u = bank[ref][m]
            v = bank[key][m]
            a = (u - y[m]) ** 2
            b = (v - y[m]) ** 2

            def ece(p):
                return abs(np.bincount((10 * p).astype(int).clip(0, 9), p - y[m])).sum() / len(p)

            def nll(p):
                return -np.log(np.where(y[m], p, 1 - p).clip(1e-12)).mean()

            row = dict(
                split=s,
                scope=scope,
                task=task,
                ref=ref,
                model=key,
                n=m.sum(),
                clocks=d[["series", "demo", "round", "seconds"]].drop_duplicates().shape[0],
                rounds=d[["series", "demo", "round"]].drop_duplicates().shape[0],
                series=d.series.nunique(),
                hits=y[m].sum(),
                rate=y[m].mean(),
                forecast=v.mean(),
                ref_forecast=u.mean(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                ref_nll=nll(u),
                nll=nll(v),
                ref_ece=ece(u),
                ece=ece(v),
                timely=((aux["lead"][m] >= 64) & y[m]).sum(),
                **stats(d, a - b),
            )
            if key == "fade" and scope == "all":
                row.update(slope=coef[m].mean(), slope_min=coef[m].min(), slope_max=coef[m].max())
            rows.append(row)

    primary = [("build", "fade")]
    checks = [
        ("static", "build"),
        ("static", "fade"),
        ("wrong", "fade"),
        ("early", "fade"),
        ("late", "fade"),
        ("linear", "fade"),
        ("linear", "linear_fade"),
    ]
    report("all", test, primary + checks)
    a = z["age"]
    g = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = np.lexsort((z["j"], z["i"], frame.seconds.to_numpy(), g))
    once = np.zeros(len(y), bool)
    once[first[np.unique(g[first], return_index=True)[1]]] = True
    clear = z["clear"]
    masks = dict(
        new=a < 1,
        middle=(a >= 1) & (a < 15),
        ramp=(a >= 15) & (a < 18),
        old=a >= 18,
        early_old=(a >= 18) & (a < 20),
        later_old=a >= 20,
        quiet=~z["fired"],
        busy=z["fired"],
        quiet_old=~z["fired"] & (a >= 18),
        young=a < 15,
        no_buildup=a >= 1,
        one_view=clear.sum(1) == 1,
        two_views=clear.sum(1) == 2,
        first=once,
        T=z["owner"],
        CT=~z["owner"],
        alternative=z["alt"],
        double_cross=z["double"],
        no_look=z["no_look"],
        silent=~z["fired"] & z["double"] & z["no_look"],
    )
    if s == "strict":
        for arena in frame["map"].unique():
            masks["only_" + arena] = frame["map"].eq(arena).to_numpy()
            masks["omit_" + arena] = ~masks["only_" + arena]
    for scope, m in masks.items():
        compare = primary
        if scope == "alternative":
            compare = primary + [("wrong", "fade")]
        report(scope, m, compare)
    for j in range(5):
        m = (bank["fade"] >= j * 0.2) & (bank["fade"] < (j + 1) * 0.2)
        report(f"bin_{j}", m, primary, task="reliability")


def reports(z, aux, s, test, bank, rows):
    frame = z["frame"]
    y = aux["hit"]
    n = len(y)
    index = np.arange(n)
    direction = aux["times"]

    def post(scope, key, chosen, pred=True):
        m = chosen & test
        if not m.any():
            return
        d = frame.iloc[m]
        value = y[m]
        tick = aux["lead"][m]
        unrelated = aux["other_hit"][m]
        one_second = value & (tick >= 64)
        earlier = unrelated < tick
        death = aux["deaths"]
        killer = aux["killer"]
        gun = aux["gun"]
        i, j = z["i"], z["j"]
        pair_kill = (
            ((death[index, i] <= 192) & (killer[index, i] == j) & gun[index, i])
            | ((death[index, j] <= 192) & (killer[index, j] == i) & gun[index, j])
        )[m]
        estimate = bank[key][m].mean() if pred else np.nan
        quant = stats(d, value.astype(float))
        assert len(d) == len(d[["series", "demo", "round"]].drop_duplicates())
        rows.append(
            dict(
                split=s,
                scope=scope,
                task="alert",
                model=key,
                n=m.sum(),
                series=d.series.nunique(),
                hits=value.sum(),
                misses=(~value).sum(),
                rate=value.mean(),
                forecast=estimate,
                timely=one_second.sum(),
                lead_median=np.median(tick[value]) / 64 if value.any() else np.nan,
                earlier_other=earlier.sum(),
                clean_lead=(one_second & (unrelated > tick)).sum(),
                old=(z["age"][m] >= 18).sum(),
                first_T=(direction[m, 0] < direction[m, 1]).sum(),
                kill=pair_kill.sum(),
                rate_low=quant.get("series_low"),
                rate_high=quant.get("series_high"),
            )
        )

    for key in ("build", "fade", "wrong"):
        alarm = select(z, bank[key], test)
        post("p50", key, alarm)
        post("quiet50", key, select(z, bank[key], test & ~z["fired"]))
    post("age18", "age", select(z, z["age"], test, 18), False)
    # First clock reaching .5 with either forecast. Compare the best
    # candidate of each method at precisely the same clock.
    shared = select(z, np.maximum(bank["build"], bank["fade"]), test)
    pool = test & np.isin(z["r"], z["r"][shared])
    chosen = {}
    for key in ("build", "fade"):
        take = select(z, bank[key], pool, 0)
        arr = np.flatnonzero(take)
        chosen[key] = arr[np.argsort(z["r"][arr])]
        post("shared", key, take)
    a, b = chosen["build"], chosen["fade"]
    np.testing.assert_array_equal(z["r"][a], z["r"][b])
    diff = y[b].astype(float) - y[a]
    rows.append(
        dict(
            split=s,
            scope="shared",
            task="selection",
            model="fade",
            ref="build",
            n=len(b),
            hits=y[b].sum(),
            swaps=(a != b).sum(),
            gained=(diff > 0).sum(),
            lost=(diff < 0).sum(),
            gain=diff.mean(),
            **stats(frame.iloc[b], diff),
        )
    )


def direction(z, aux, rows):
    from competition16 import degrees

    _, h = development()[:2]
    r = z["r"]
    i = z["i"]
    j = z["j"]
    row = np.arange(len(i))
    time = aux["times"]
    y = time[:, 0] < time[:, 1]

    def choice(t):
        angle = degrees(h[r, t])
        a = angle[row, i, j]
        b = angle[row, j, i]
        return np.where(a == b, 0.5, np.where(a < b, y, ~y).astype(float))

    old = choice(-3)
    now = choice(-1)
    first = aux["hit"] & (time[:, 0] != time[:, 1])
    age = z["age"]
    owner = z["owner"] == y
    for scope, m in dict(
        all=first,
        middle=(age >= 1) & (age < 15),
        ramp=(age >= 15) & (age < 18),
        old=age >= 18,
        no_shots=~z["fired"],
        delayed=aux["lead"] >= 64,
        quiet_old=(age >= 18) & ~z["fired"],
    ).items():
        m = m & first
        diff = now[m] - old[m]
        f = z["frame"].iloc[m]
        rows.append(
            dict(
                split="strict",
                scope=scope,
                task="first_actor",
                ref="one_second_before",
                model="current_angle",
                n=m.sum(),
                hits=now[m].sum(),
                series=f.series.nunique(),
                rate=now[m].mean(),
                earlier_rate=old[m].mean(),
                owner_rate=owner[m].mean(),
                swaps=(diff != 0).sum(),
                gain=diff.mean(),
                **stats(f, diff),
            )
        )


def delayed(z, aux, s, ordinary, rows):
    """Exploratory prospective target. A hit at tick 63 is a miss."""
    frame = z["frame"]
    tick = aux["lead"]
    y = (tick >= 64) & (tick <= 192)
    age = z["age"]
    mats = design(z)
    # The third predictor follows inspection of the age strata and is post hoc.
    band = (age >= 18) & (age < 20)
    use = {key: mats[key] for key in ("build", "fade")}
    use["band"] = np.c_[mats["build"], band, age >= 20]
    test, bank, _ = predict(z, s, use, y)
    for ref, key in (("build", "fade"), ("build", "band"), ("fade", "band")):
        v = bank[key][test]
        u = bank[ref][test]
        a = (u - y[test]) ** 2
        b = (v - y[test]) ** 2
        rows.append(
            dict(
                split=s,
                scope="all",
                task="timely",
                n=test.sum(),
                ref=ref,
                model=key,
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                rate=y[test].mean(),
                forecast=v.mean(),
                ref_forecast=u.mean(),
                hits=y[test].sum(),
                **stats(frame.iloc[test], a - b),
            )
        )

    def show(scope, key, m, p=None):
        if not m.any():
            return
        actual = y[m]
        premature = (tick[m] < 64).sum()
        nohit = (tick[m] > 192).sum()
        assert actual.sum() + premature + nohit == m.sum()
        ci = stats(frame.iloc[m], actual.astype(float))
        rows.append(
            dict(
                split=s,
                scope=scope,
                task="timely_alert",
                model=key,
                n=m.sum(),
                hits=actual.sum(),
                rate=actual.mean(),
                forecast=p[m].mean() if p is not None else np.nan,
                premature=premature,
                misses=nohit,
                timely=actual.sum(),
                rate_low=ci.get("series_low"),
                rate_high=ci.get("series_high"),
                clean_lead=(actual & (aux["other_hit"][m] > tick[m])).sum(),
            )
        )

    for key, p in bank.items():
        show("p25", key, select(z, p, test, 0.25), p)
        show("quiet25", key, select(z, p, test & ~z["fired"], 0.25), p)
    show("p50", "original", select(z, ordinary["fade"], test))
    show("quiet50", "original", select(z, ordinary["fade"], test & ~z["fired"]))
    show("age18_20", "age", select(z, age, test & band, 18))
    show("quiet18_20", "age", select(z, age, test & band & ~z["fired"], 18))
    # Retrospective matched-volume threshold per panel. It uses no labels
    # but would not be known during a replay. Retain first crossings.
    g = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for key, p in dict(**bank, original=ordinary["fade"]).items():
        peak = np.full(g.max() + 1, -1.0)
        np.maximum.at(peak, g[test], p[test])
        if (peak >= 0).sum() >= 50:
            threshold = np.sort(peak)[-50]
            chosen = select(z, p, test, threshold)
            assert chosen.sum() == 50
            show("volume50", key, chosen, None if key == "original" else p)


def main():
    z = read()
    aux = reveal(z)
    matrices = design(z)
    rows = []
    for s in SPLITS:
        test, bank, coef = predict(z, s, matrices)
        if s == "strict":
            assert test.all()
            archive(z, aux, bank)
        losses(z, aux, s, test, bank, coef, rows)
        reports(z, aux, s, test, bank, rows)
        delayed(z, aux, s, bank, rows)
    direction(z, aux, rows)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "teakcue.csv", float_format="%.10f", index=False)
    cols = [
        "split",
        "scope",
        "task",
        "ref",
        "model",
        "n",
        "hits",
        "rate",
        "forecast",
        "base",
        "score",
        "gain",
        "series_low",
        "series_high",
    ]
    print(
        t.query("scope=='all' and ref=='build' or split=='strict' and task=='first_actor'")[cols]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
