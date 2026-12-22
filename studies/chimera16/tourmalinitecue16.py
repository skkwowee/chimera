"""Tourmalinite. Can a teammate locate a gun source by pooling bearings?

Development only. Same eligible preplant wounds and 26280 quiet helpers
as Labradorite. No future filters. Primary before scoring is strict Brier
of Joint vs Solo for that helper personally doing firearm damage to the
wound shooter in the next 128 ticks, through earlier round end. Evaluate
successful surviving trades and signed turns separately. Helper rows may
overlap across events. Intervals resample whole series holding predictions
fixed. Maps and Teams are overlapping refits. Strict excludes both teams,
event and map for each prediction. Positive differences mean lower loss, or higher success on naming.
All models assume instantly shared observations. These are offline
spectator estimates, not measured audio, awareness, intent or causality.

Each wound is an unambiguous opposing gun injury to a player free of
such damage in the prior second. Both opponents alive and no deaths
at the cutoff. At least two other allies alive. Eligible helpers have
neither discharge nor HP damage in the past 32 ticks including zero
and no estimated enemy screen at zero. Each listener gets 30 degree
anonymous gun sectors over -7..0 inside a nominal 2000-unit radius.
Any nearby friendly shooter masks that channel and bin for a listener.
No source identity or precise distance. Step history, wall probes,
friendly poses, past motion, ally direction, health, clock and previous
anonymous contacts enter the direct forecast. Hidden truth is used
only to define the simulator, fit training targets and score predictions.

Consider 160 hypotheses at the wounded player's eye level. Weight by
that player's facing and whether a wall blocks a possible shot. Solo
updates these weights with the helper's reported sectors via fuzzy
angular agreement and range. Joint multiplies in reports of the other
living allies except the victim, tempering each contribution to power
.72 and leaving a .03 floor for unrelated shots. Multiple bearings
need not indicate a common source. No known origin enters this fit.
Summaries include inferred direction, range, and whether each plausible
position could be covered by the helper now or after extrapolation
(half a second from the last quarter, 100-unit cap, eye and waist
wall veto). Probes omit smoke, flash, recoil and changes of elevation.
Real screen flags include smoke, flash, scope and field of view.

Wrong substitutes other listening poses cyclically. Rotate shifts
their reported sectors by 90 degrees. Past uses the preceding bin.
Static and reverse remove or reverse the extra movement test. Direction
omits extra coverage. Direct adds the victim's raw gun-sector features.
Bridge also intersects their sector with the common hypothesis set.
Side rotates the victim bearing. Old shifts that bin to -15..-8.
Wrong_helper cycles the final coverage update. Exploratory Bearings
pools world-space headings from the same reports without reconstructing
intersection, and Triad also adds Joint and Bridge geometry.

Source gives squared error of sine/cosine means against actual source
direction. Log_range uses log(1+range/200). Probe assesses static ray
access directly. Wall and View regress on current wall-only access and
a possible on-screen shooter 16 ticks later. Turn is the first signed
25 degree yaw excursion sampled at +8,+16,+24,+32 with missing poses
counting as no new turn. Toward reduces shooter error at least 20
degrees to within 30. All other targets stop at +128 or round end.
Trade requires shooter killing the victim first, then the helper killing
that shooter, both by firearm, and surviving. Safe requires damage and
survival. Delayed requires first personal shot >=32 ticks after decision
and no later than the hit. Calls use first crossing per round then
highest score, median seconds of correct lead, half requires a first
shot >=32 ticks after decision by the endpoint, second requires the event
at least 64 ticks after decision. Naming selects one at each wound with
multiple eligible helpers, keeping all cases with no future answer.
Remote means no own report but another non-victim report. Off places
the ally and the sole own report on opposite sides. First is a fresh
report with no earlier nearby discharges or sampled prior screen.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, eye, norm
from garnetcue16 import stats
from hematitecue16 import mesh_for
from history16 import OUT
from labradoritecue16 import base, bearing, condition, cosine, load, sine, unsigned, wrap
from onyxcue16 import alerts
from peonycue16 import slot
from sight16 import clear
from varisciteview16 import ridge

D = np.array([-180, -145, -110, -85, -65, -48, -32, -20, -12, -6, 0, 6, 12, 20, 32, 48, 65, 85, 110, 145], dtype="f")
R = np.array([90, 220, 425, 700, 1050, 1450, 1950, 2600], dtype="f")


def routes(t, c):
    a = t["anchor"]
    g = c["g"]
    x = c["p"][:, 5]
    past = c["p"][:, 2]
    origin = eye(a)
    yaw = np.deg2rad(a[:, 3, None] + np.repeat(D, len(R)))
    v = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=2)
    targets = origin[:, None] + v * np.tile(R, len(D))[None, :, None]
    q = eye(x)
    shift = q - eye(past)
    shift[:, 2] = 0
    shift *= np.minimum(2.0, 100 / norm(shift).clip(min=1))[:, None]
    prior = np.zeros(targets.shape[:2], bool)
    lanes = np.zeros((len(x), yaw.shape[1], 3), bool)
    arenas = t["frame"]["map"].to_numpy()
    for arena in np.unique(arenas):
        scene, mesh, tri = mesh_for(arena)
        j = np.flatnonzero(arenas == arena)
        k = np.flatnonzero(arenas[g] == arena)
        n = targets.shape[1]
        prior[j] = clear(scene, np.repeat(origin[j], n, axis=0), targets[j].reshape(-1, 3)).reshape(-1, n)
        goal = targets[g[k]].reshape(-1, 3)
        for col, sign in enumerate([0, 1, -1]):
            future = q[k] + sign * shift[k]
            if sign:
                low = q[k] - np.array([0, 0, 30], dtype="f")
                ok = clear(scene, q[k], future) & clear(scene, low, low + sign * shift[k])
                future[~ok] = q[k[~ok]]
            lanes[k, :, col] = clear(scene, np.repeat(future, n, axis=0), goal).reshape(-1, n)
        del scene, mesh, tri
    xdiff = targets[g] - q[:, None]
    beta = wrap(angle(xdiff) - x[:, 3, None]).astype("f")
    length = norm(xdiff)
    prior = (0.08 + 0.92 * prior) * (0.20 + 0.80 * np.exp(-abs(np.repeat(D, len(R))) / 20))
    return dict(prior=prior.astype("f"), angle=beta, length=length, lanes=lanes)


def labels(t, c):
    # Labels from the spectator replay only.
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e, :6]
        off = a["off"][:6]
    with np.load(OUT / "salalbank-local.npz") as a:
        q = np.searchsorted(a["e"], e)
        np.testing.assert_array_equal(a["e"][q], e)
        g = c["g"]
        geom = a["geom"]
        y = geom[q[g], 3, c["j"] % 5, 5 + t["k"][g] % 5, :]
        later = geom[q[g], 5, c["j"] % 5, 5 + t["k"][g] % 5, :]
        known = a["signal"][q, t["v"] % 5, :4, 5].astype(bool)
        assert np.all(y[:, 0] > 0) and np.all(y[c["ok"], 3] == 0)
    sector = recipient(t, x, off)
    np.testing.assert_array_equal(known, sector.any(2)[:, ::-1])
    return sector, dict(
        view=later[:, 3], range=-650 * np.log(y[:, 0]), wall=y[:, 1], clear=y[:, 1] * (1 - y[:, 2]), yaw=c["target"]
    )


def recipient(t, x, off):
    # Same thresholds and friendly masking as on the other listeners.
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    fire = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    start, end = np.searchsorted(fire[:, 0], [t["r"], t["r"] + 1])
    n = end - start
    u = np.repeat(np.arange(len(n)), n)
    at = np.arange(len(u)) + (start - n.cumsum() + n)[u]
    lag = fire[at, 1] - t["tick"][u]
    src = fire[at, 2]
    valid = (lag >= -31) & (lag <= 0) & (src != t["v"][u])
    u, lag, src = u[valid], lag[valid], src[valid]
    right = off.searchsorted(lag)
    left = right - 1
    ratio = ((lag - off[left]) / (off[right] - off[left]))[:, None]

    def pos(actor):
        return x[u, left, actor, :3] * (1 - ratio) + x[u, right, actor, :3] * ratio

    delta = pos(src) - pos(t["v"][u])
    seen = norm(delta) <= 2000
    win = -lag // 8
    tag = 4 * u + win
    mask = np.bincount(tag[seen & (src // 5 == t["v"][u] // 5)], minlength=4 * len(n)) > 0
    seen &= ~mask[tag]
    bucket = ((angle(delta) - t["anchor"][u, 3] + 15) // 30).astype(int) % 12
    out = np.zeros((len(n), 4, 12), bool)
    out[u[seen], win[seen], bucket[seen]] = True
    return out


def listener(z, reports, permutation=None):
    beta = z["angle"]
    length = z["length"]
    if permutation is not None:
        beta = beta[permutation]
        length = length[permutation]
    # A sector covers +/-15 degrees, with fuzzy tails for off-center rays.
    delta = np.full(beta.shape, 180, dtype="f")
    for i in range(12):
        rows = np.flatnonzero(reports[:, i])
        delta[rows] = np.minimum(delta[rows], abs(wrap(beta[rows] - 30 * i)))
    match = np.exp(-0.5 * (np.maximum(delta - 12, 0) / 10) ** 2)
    match *= np.clip((2150 - length) / 220, 0, 1)
    loglike = np.log(0.03 + 0.97 * match)
    loglike[~reports.any(1)] = 0
    return loglike


def pooled(t, logs):
    # Sum third-party evidence excluding the helper being evaluated.
    g = t["g"]
    return (np.add.reduceat(logs, t["begin"], axis=0)[g] - logs) * 0.72


def predictions(t, c, z, sector):
    reports = c["audio"][:, 1, 0]
    beta = z["angle"]
    prior = np.log(z["prior"])[t["g"]]
    own = listener(z, reports)
    other = pooled(t, own)
    head = sine(beta)
    ahead = cosine(beta)
    reach = np.exp(-z["length"] / 800)
    d = np.log1p(z["length"] / 200)
    facing = np.exp(-np.abs(beta) / 23)
    open_, approach, back = z["lanes"].transpose(2, 0, 1)
    initial = [
        head,
        ahead,
        d,
        reach,
        facing,
        open_,
        open_ * head,
        reach * head,
        open_ * reach,
        open_ * facing,
        facing * reach,
    ]

    def summary(logp):
        p = np.exp(logp - logp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return np.column_stack(
            [
                np.einsum("ij,ij->i", p, col)
                for col in [*initial, approach, approach * reach, approach * facing, back, back * reach, back * facing]
            ]
        )

    out = {
        "prior": summary(prior),
        "solo": summary(prior + own),
        "joint": summary(prior + own + other),
        "others": summary(prior + other),
    }
    wrong = pooled(t, listener(z, reports, t["wrong"]))
    out["wrong"] = summary(prior + own + wrong)
    del wrong
    old = pooled(t, listener(z, c["audio"][:, 1, 1]))
    out["past"] = summary(prior + own + old)
    del old
    out["rotate"] = summary(prior + own + pooled(t, listener(z, np.roll(reports, 3, axis=1))))
    v = dict(
        angle=np.broadcast_to(np.repeat(D, len(R)), z["prior"].shape),
        length=np.broadcast_to(np.tile(R, len(D)), z["prior"].shape),
    )
    for k, r in (("bridge", sector[:, 0]), ("side", np.roll(sector[:, 0], 3, axis=1)), ("old", sector[:, 1])):
        out[k] = summary(prior + own + other + listener(v, r)[t["g"]])
    return out


def input_features(t, c, s, sector):
    motion, screen, h = base(t, c)
    step = c["audio"][:, 0]
    gun = c["audio"][:, 1]
    n = gun[:, 0].any(1)
    g = c["g"]
    others = np.bincount(g, weights=n)[g] - n
    hist = np.column_stack(
        [a for r in [step[:, 0], step[:, 1:].any(1), gun[:, 1:].any(1)] for a in (unsigned(r), bearing(r, h))]
    )
    raw = np.c_[
        motion,
        screen,
        hist,
        unsigned(gun[:, 0]),
        others,
        others * h["near"],
        n * h["near"],
        t["now"][:, 6],
        n * h["front"],
        s["prior"][:, :14],
    ]
    own = np.c_[raw, condition(gun[:, 0], h)]
    solo = np.c_[own, 2 * (s["solo"][:, :14] - s["prior"][:, :14])]
    # Compare equal-size current vs frozen/peer/old/rotated additions.
    dif = {k: 2 * (v - s["solo"]) for k, v in s.items() if k not in ("solo", "prior")}
    joint = dif["joint"]
    x = dict(
        raw=raw,
        own=own,
        solo=solo,
        static=np.c_[solo, joint[:, :11]],
        reverse=np.c_[solo, joint[:, :11], joint[:, 14:]],
        other_only=np.c_[raw, 2 * (s["others"][:, :14] - s["prior"][:, :14])],
    )
    for k in ("joint", "wrong", "past", "rotate"):
        x[k] = np.c_[solo, dif[k][:, :14]]
    gun_v = sector[:, 0][g]
    x["direct"] = np.c_[x["joint"], unsigned(gun_v), bearing(gun_v, h), gun_v * h["near"][:, None]]
    for k in ("bridge", "side", "old"):
        x[k] = np.c_[x["direct"], 2 * (s[k][:, :14] - s["joint"][:, :14])]
    x["wrong_helper"] = np.c_[x["direct"], 2 * (s["bridge"][:, :14] - s["joint"][:, :14])[t["wrong"]]]

    # Direct team controls share the same instantaneous sector measurements.
    # Center other listeners in world azimuth and pool, excluding self.
    def vector(report, axis):
        beta = axis[:, None] + np.arange(12) * 30
        weighted = report / report.sum(1, keepdims=True).clip(min=1)
        return np.c_[(weighted * sine(beta)).sum(1), (weighted * cosine(beta)).sum(1)]

    def observer(v):
        left = v[:, 0] * cosine(c["yaw"]) - v[:, 1] * sine(c["yaw"])
        front = v[:, 1] * cosine(c["yaw"]) + v[:, 0] * sine(c["yaw"])
        return np.c_[left, front, left * h["near"], front * h["near"], np.hypot(left, front)]

    v = vector(gun[:, 0], c["yaw"])
    w = vector(gun_v, t["anchor"][g, 3])
    p = pooled(t, v) / np.maximum(others, 1)[:, None]
    x["bearings"] = np.c_[solo, observer(p), observer(w), unsigned(gun_v), bearing(gun_v, h)]
    x["triad"] = np.c_[x["bearings"], joint[:, :14], dif["bridge"][:, :14]]
    x["direction"] = np.c_[solo, joint[:, [0, 1, 2, 3, 4, 7, 10]]]
    return x, n, others


def strata(victim, c, own, count):
    m = c["ok"]
    sector = wrap(c["audio"][:, 1, 0].argmax(1) * 30)
    remote = (count > 0) & ~own
    both = (count > 0) & own
    opposing = (
        (abs(c["rel"]) >= 15)
        & (abs(c["rel"]) <= 165)
        & (abs(sector) >= 30)
        & (abs(sector) <= 150)
        & (sector * c["rel"] < 0)
    )
    return dict(
        all=m,
        remote=m & remote,
        both=m & both,
        recipient=m & victim[:, 0][c["g"]].any(1),
        off=m & opposing & (c["audio"][:, 1, 0].sum(1) == 1),
        stationary=m & c["still"],
        clean=m & c["clear"] & c["silent"],
        near=m & (c["near"] >= np.exp(-600 / 650)),
        first=m & c["initial"] & c["clear"],
        many=m & (count >= 2),
    )


def compare(rows, c, test, y, p, q, m, model, ref, subset="all", split="fixed"):
    index = np.flatnonzero(m)
    if len(index) < 20:
        return
    loss = np.square(y[index] - p[index]).sum(1)
    prior = np.square(y[index] - q[index]).sum(1)
    change = prior - loss
    detail = {}
    if y.shape[1] == 1:
        detail = dict(events=y[index].sum(), mean=y[index].mean(), expected=p[index].mean())
    rows.append(
        dict(
            test=test,
            split=split,
            model=model,
            ref=ref,
            subset=subset,
            n=len(index),
            wounds=len(np.unique(c["g"][index])),
            err=loss.mean(),
            prev=prior.mean(),
            gain=change.mean(),
            **detail,
            **stats(c["f"].iloc[index], change),
        )
    )


def localization(s, tr, scopes, c, rows):
    for test, y, A in [
        ("source", np.c_[sine(tr["yaw"]), cosine(tr["yaw"])], slice(0, 2)),
        ("log_range", np.log1p(tr["range"][:, None] / 200), slice(2, 3)),
        ("probe", tr["wall"][:, None], slice(5, 6)),
    ]:
        for model, ref in [
            ("joint", "solo"),
            ("joint", "wrong"),
            ("joint", "past"),
            ("solo", "prior"),
            ("bridge", "joint"),
            ("bridge", "side"),
            ("bridge", "old"),
        ]:
            for name, q in scopes.items():
                if name != "all" and (
                    (model, ref) not in {("joint", "solo"), ("bridge", "joint")}
                    or name not in {"remote", "near", "both", "recipient"}
                ):
                    continue
                compare(rows, c, test, y, s[model][:, A], s[ref][:, A], q, model, ref, name)


def fit(t, c, x, tr, scopes, rows):
    v = c["y"]
    delay = (c["shot"] >= 32) & (c["shot"] <= c["hit"])
    outcomes = dict(
        hit=v["hit"],
        trade=v["trade"],
        safe=v["clean"],
        delayed=v["hit"] & delay,
        wall=tr["wall"],
        view=tr["view"],
        toward=v["toward"],
    )
    y = np.column_stack([*outcomes.values(), c["turn"] > 0, c["turn"] < 0, c["turn"] == 0]).astype(float)
    labels = {name: slice(k, k + 1) for k, name in enumerate(outcomes)}
    labels["turn"] = slice(-3, None)
    forecasts = {}
    for name, matrix in x.items():
        out = ridge(matrix, y, c["ok"], t["group"][c["g"]], t["folds"], 80, True)
        for split, p in out.items():
            p = np.clip(p, 0.0001, 0.9999)
            p[:, -3:] /= p[:, -3:].sum(1, keepdims=True)
            forecasts.setdefault(split, {})[name] = p
    pairs = [
        ("triad", "bearings"),
        ("static", "direction"),
        ("joint", "direction"),
        ("joint", "solo"),
        ("joint", "wrong"),
        ("joint", "past"),
        ("joint", "rotate"),
        ("joint", "static"),
        ("joint", "reverse"),
        ("joint", "own"),
        ("solo", "own"),
        ("own", "raw"),
        ("other_only", "raw"),
        ("bridge", "direct"),
        ("bridge", "joint"),
        ("bridge", "wrong_helper"),
        ("bridge", "side"),
        ("bridge", "old"),
        ("bridge", "solo"),
    ]
    for split, bank in forecasts.items():
        for label, a in labels.items():
            for model, ref in pairs:
                for subset, m in scopes.items():
                    if subset != "all" and (
                        split != "strict"
                        or label not in {"hit", "trade", "turn", "view"}
                        or (model, ref)
                        not in {("joint", "solo"), ("bridge", "direct"), ("bridge", "solo"), ("triad", "bearings")}
                    ):
                        continue
                    compare(rows, c, label, y[:, a], bank[model][:, a], bank[ref][:, a], m, model, ref, subset, split)
    ranks(t, c, forecasts, rows)
    return forecasts["strict"]


def calls(t, c, bank, rows):
    g = c["g"]
    z = dict(r=t["r"][g], tick=t["tick"][g])
    for target, index, thresholds in [("hit", 0, [0.1, 0.2, 0.3, 0.4]), ("trade", 1, [0.05, 0.10, 0.15, 0.20])]:
        v = c["y"][target]
        lead = c["hit"] if target == "hit" else c["killed"]
        for name in ["raw", "own", "solo", "joint", "direct", "bridge", "triad", "bearings"]:
            p = bank[name][:, index]
            for threshold in thresholds:
                at = alerts(z, 0, c["ok"] & (p >= threshold), p)
                if len(at) < 5:
                    continue
                ok = at[v[at]]
                rows.append(
                    dict(
                        test="calls_" + target,
                        split="strict",
                        model=name,
                        threshold=threshold,
                        n=len(at),
                        events=len(ok),
                        expected=p[at].mean(),
                        mean=v[at].mean(),
                        lead=np.median(lead[ok]) / 64 if len(ok) > 0 else 0,
                        half=((c["shot"][ok] >= 32) & (c["shot"][ok] <= lead[ok])).sum(),
                        second=(lead[ok] >= 64).sum(),
                        safe=c["y"]["trade"][at].sum(),
                        **stats(c["f"].iloc[at], v[at].astype(float)),
                    )
                )


def ranks(t, c, forecasts, rows):
    # All wounds with at least two eligible helpers, equal importance.
    # Choose a helper at impact even if no response will actually arrive.
    m = c["ok"]
    g = c["g"]
    eligible = np.add.reduceat(m.astype(int), t["begin"]) >= 2
    cases = np.flatnonzero(eligible)
    for split, bank in forecasts.items():
        for event, index in [("hit", 0), ("trade", 1)]:
            picks = {}
            for model in ["raw", "solo", "joint", "bridge", "bearings", "triad"]:
                prob = bank[model][:, index]
                # Keep ties deterministic in original slot order.
                best = np.maximum.reduceat(np.where(m, prob, -1), t["begin"])
                picks[model] = np.minimum.reduceat(
                    np.where(m & (prob == best[g]), np.arange(len(m)), len(m)), t["begin"]
                )[cases]
            for model, ref in [("joint", "solo"), ("bridge", "joint"), ("triad", "bearings"), ("triad", "raw")]:
                i, j = picks[model], picks[ref]
                np.testing.assert_array_equal(g[i], cases)
                np.testing.assert_array_equal(g[j], cases)
                y = c["y"][event].astype(float)
                u, v = y[i], y[j]
                lag = c["hit"] if event == "hit" else c["killed"]
                rows.append(
                    dict(
                        test="name_" + event,
                        split=split,
                        subset="multi",
                        model=model,
                        ref=ref,
                        n=len(i),
                        events=u.sum(),
                        base_events=v.sum(),
                        mean=u.mean(),
                        expected=bank[model][i, index].mean(),
                        changed=(i != j).sum(),
                        added=(u > v).sum(),
                        lost=(u < v).sum(),
                        gain=(u - v).mean(),
                        half=((u == 1) & (c["shot"][i] >= 32) & (c["shot"][i] <= lag[i])).sum(),
                        second=((u == 1) & (lag[i] >= 64)).sum(),
                        **stats(c["f"].iloc[i], u - v),
                    )
                )


def examples(t, c, bank, scopes, sector, s):
    g = c["g"]
    z = dict(r=t["r"][g], tick=t["tick"][g])
    for name, ref in [("joint", "solo"), ("bridge", "direct")]:
        p = bank[name][:, 0]
        q = bank[ref][:, 0]
        for label, ok in [
            ("slow_trade", c["y"]["trade"] & (c["shot"] >= 32) & (c["shot"] <= c["hit"])),
            ("trade", c["y"]["trade"]),
            ("late", c["y"]["hit"] & (c["shot"] >= 32)),
            ("remote", c["y"]["hit"] & scopes["remote"]),
            ("miss", ~c["y"]["hit"]),
        ]:
            idx = alerts(z, 0, c["ok"] & (p >= 0.1), p)
            at = idx[ok[idx]]
            if not len(at):
                continue
            i = at[(p - q)[at].argmax()]
            f = c["f"].iloc[i]
            w = g[i]
            report = c["audio"][:, 1, 0]
            print(
                "EX",
                label,
                name,
                f.series,
                f.demo,
                int(f["round"]),
                z["r"][i],
                z["tick"][i],
                slot(c["j"][i]),
                slot(t["k"][w]),
                "ally",
                slot(t["v"][w]),
                "own",
                np.flatnonzero(report[i]) * 30,
                "victim",
                np.flatnonzero(sector[w, 0]) * 30,
                "n_other",
                report[g == w].any(1).sum() - int(report[i].any()),
                "true_yaw",
                round(c["target"][i]),
                "ally_angle",
                round(c["rel"][i]),
                "turn",
                round(c["turn"][i]),
                "p/ref",
                round(p[i], 3),
                round(q[i], 3),
                "access prior/solo/joint/bridge",
                *(round(float(s[k][i, 5]), 2) for k in ("prior", "solo", "joint", "bridge")),
                "turn shot hit victim_fell killed lost",
                *(int(c[k][i]) for k in ("lead", "shot", "hit", "victim_fell", "killed", "lost")),
                flush=True,
            )


def main():
    t, c = load()
    sector, tr = labels(t, c)
    s = predictions(t, c, routes(t, c), sector)
    x, n, m = input_features(t, c, s, sector)
    scopes = strata(sector, c, n, m)
    assert scopes["all"].sum() == 26280
    rows = []
    localization(s, tr, scopes, c, rows)
    bank = fit(t, c, x, tr, scopes, rows)
    calls(t, c, bank, rows)
    examples(t, c, bank, scopes, sector, s)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tourmalinitecue.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.test == "hit") & (out.subset == "all") & (out.split == "strict"),
            ["model", "ref", "n", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
