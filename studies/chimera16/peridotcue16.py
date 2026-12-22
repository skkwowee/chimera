"""Peridot. Should the observer stay with a likely responder or switch?

Development only. Reuse Onyx ordered 0..38 tick poses, visibility and
Initial helpers, 1676 preplant wounds. Injury is the first clock. At +38
keep living helpers with no personal gunfire or potential enemy screen
on any tick from impact. No future activity or survival condition.
A response is personal opposing gun HP damage to the original shooter
through +128. Trade additionally requires that shooter to gun-kill the
wounded teammate before the helper gun-kills that shooter and survives
to +128 or round end. These are observer outcomes. Anonymous gun sectors,
view proxies and movement cannot establish hearing, intent, communication
or causal help. Read the parent Onyx and Malachite studies for definitions.

Primary before scoring. Among wounds with >=2 eligible +38 helpers and
at least one by +128 damaging the original attacker, score conditional
Brier for WHICH eligible helper first inflicts that damage. Simultaneous
first returns split one unit. Sum squared losses over those in the same
wound. Normalize Onyx Lock vs Travel clipped response probabilities
with 0.005 added per helper. Score one observation per wound. Compare
also on all multi-helper risk sets including no response, holding the
same Travel any-hit mass fixed as 1 minus the product of non-hit rates.
Forecast choice never sees a future response. Both early and updated
scores use only information at their respective clocks. Evaluating the
early forecast on the smaller candidate menu is retrospective only.

Shift substitutes a different eligible teammate's entire yaw-alignment
block within each wound. Stale substitutes +16 orientation. Oracle uses
true attack geometry. Peer augments Lock with relative physical support,
colleague alignment and actions through +38. Shift is unchanged for
lone eligible helpers. No teamwork label is available. Two hits count two distinct helpers ever hitting this same
opponent. A shot is any personal gun discharge, including unrelated
fire. Wound-level joint activity is descriptive. Look at the amount of
evidence before interpreting apparent differences in small cells.

Secondary, chosen after seeing the nearest-ally comparison. Fit
regularized conditional multinomial logit on outer training wounds with
a qualifying return, predicting identity given a return among eligible
helpers. Distance uses proximity and nearest status at injury. Geometry
adds pose, movement and readiness through +38. Pose adds alignment to
the report, Old_pose substitutes +16 yaw. Resolve estimates personal
risk using History probability of any response times Pose identity
probability. Start applies the same idea at injury, with a fitted
distance-only assignment on all initial candidates. Range substitutes
a distance-only assignment at +38. Multiple responders are possible,
so this approximation can undercount personal hits. Contrast rows give aligned (old) and
unaligned (loss) helper rates in wounds containing both, or residual
rates subtracting the stated model. Each wound has equal weight.
Aligned requires yaw within 25 degrees of the report at +38.

Calibration. Within each outer training panel, form out-of-sample scores
with three inner folds grouped by series. Fit a regularized logistic
recalibration on those predictions, using raw ridge scores transformed
by asinh to preserve distinctions even below zero. History also uses the
earlier prediction. Fit all inner models on outer-training games only.
Strict excludes both teams, event and map. Teams excludes both teams
and event. Maps excludes the map. Refits overlap. Series intervals fix
the fits and resample whole series. Positive gain reduces Brier loss.

Synchrony is descriptive and restricted to wounds where two or more
eligible helpers subsequently fired. Average all pairs per wound and
test how often first gunfire times differ by <=8 or <=16 ticks. The
reference replaces each member in turn with a firing helper from
another series matched on alignment and wounded ally being alive at
+38. Resample wounds by series with those references fixed. Dual
means two or more helpers aligned, not necessarily the shooters.
Common timing could reflect shared action by the opponent or a short
round. It does not establish directed coordination.

Watch policies use one initial wound per round, selected chronologically
before reading outcomes. Early issues a named 15% call at injury. Wait
issues at +38. Update keeps an early notification if its helper already
acted, became exposed, died or the round ended by +38. Otherwise it
tests the same call again, withdrawing it if confidence drops below the
threshold. Switch also allows another helper to take the place, and
New allows a first call at +38 on previously silent clocks. Withdrawals
cannot undo earlier warnings. Lead uses the earliest active call to the
final named player, including +0 for retained calls. Long requires a
second before both personal discharge and return HP. Misses include
round end or target dying by other means. Plain uses Early and Lock.
Calibrated uses Initial and History.
Control uses Early and Travel. Resolve uses Initial and Resolve. Watch
uses Start and Resolve. Range uses Start and Range. First_contact is the
first alert issued without any changes. Same and Switch in the
revision breakdown are based on current top names at +38, even if
an earlier preferred helper was higher than threshold too. Policies use
strict forecasts. Renew rows give all refits for still-eligible 15%
Start alerts. These are exploratory, with no threshold tuning. Renew
also compares competing updates on identical named players.
"""

import numpy as np
import pandas as pd
from garnetcue16 import stats
from history16 import OUT
from onyxcue16 import angle, cosine, design, med, norm, prepare, wrap
from peonycue16 import slot
from scipy.special import expit
from varisciteview16 import ridge


def grouping(z):
    key = np.column_stack([z[k] for k in ("r", "tick", "ally", "attacker")])
    _, idx, g = np.unique(key, axis=0, return_index=True, return_inverse=True)
    assert len(idx) == 1676
    z.update(g=g, idx=idx, n=len(idx), wound=z["f"].iloc[idx].reset_index(drop=True))
    first = np.unique(z["r"][idx], return_index=True)[1]
    z["first"] = np.isin(np.arange(len(idx)), first)
    assert np.all(z["group"][idx[g]] == z["group"])
    z["event"] = z["hit"] <= 128
    live = (z["face"][:, 38, 5] > 0) & (z["lost"] > 38) & (z["shot"] > 38) & ~z["screen"].any(1)
    assert live.sum() == 3194 and (z["hit"][live] > 38).all()
    z["active"] = live
    spin = wrap(z["face"][:, 38, 3] - z["face"][:, 0, 3])
    z["gap"] = abs(wrap(spin - z["cue"]))
    z["align"] = z["gap"] <= 25
    z["fresh"] = (
        z["align"]
        & (abs(z["cue"]) - z["gap"] >= 25)
        & (abs(wrap(z["face"][:, :17, 3] - z["face"][:, 0, None, 3])) <= 5).all(1)
    )
    return z


def total(z, x):
    return np.bincount(z["g"], weights=x, minlength=z["n"])


def first(z, x, m):
    y = np.full(z["n"], 999)
    np.minimum.at(y, z["g"][m], x[m])
    take = m & (x <= 128) & (y[z["g"]] == x)
    return take / np.maximum(total(z, take)[z["g"]], 1), y <= 128


def select(z, p, m):
    out = np.full(z["n"], -1, int)
    order = np.lexsort((z["actor"], -p, z["g"]))
    order = order[m[order]]
    g, j = np.unique(z["g"][order], return_index=True)
    out[g] = order[j]
    return out


def augment(z, late):
    g = z["g"]
    j = np.flatnonzero(z["active"])
    order = j[np.lexsort((z["actor"][j], g[j]))]
    _, beg, count = np.unique(g[order], return_index=True, return_counts=True)
    who = np.arange(len(g))
    who[order] = order[
        np.repeat(beg, count) + (np.arange(len(j)) + 1 - np.repeat(beg, count)) % np.repeat(count, count)
    ]
    assert (g == g[who]).all()
    cut = late["travel"].shape[1]
    late["shift"] = np.c_[late["travel"], late["lock"][who, cut:]]
    # Candidate pairs within a wound. Include earlier participants who
    # cease to qualify as silent by the update, using their prefix only.
    a, b = np.where(g[:, None] == g[None, :])
    a, b = a[a != b], b[a != b]
    face = z["face"]
    q = face[:, 38]
    pos = q[:, :2]
    away = norm(pos[b] - pos[a])
    nearby = np.exp(-away / 400)
    live = q[b, 5] > 0
    active = z["active"][b]
    weight = nearby * live
    rel = cosine(q[a, 3] - q[b, 3])
    closer = z["near"][b] > z["near"][a]
    angle_diff = cosine((face[b, 0, 3] + z["cue"][b]) - (face[a, 0, 3] + z["cue"][a]))
    travel = pos - face[:, 0, :2]
    moving = norm(travel[b]) > 24
    sync = cosine(angle(travel[a]) - angle(travel[b])) * moving * (norm(travel[a]) > 24)
    clear = z["shot"][b] <= 38
    seen = z["screen"][b].any(1)
    aim = z["align"][b] & active
    paired = np.c_[
        live,
        active,
        weight,
        nearby * active,
        angle_diff * active,
        sync * live,
        rel * live,
        closer * live,
        aim,
        weight * aim,
        z["fresh"][b] & active,
        clear,
        seen,
        seen * clear,
        aim * angle_diff,
        closer * aim,
        aim * z["align"][a],
        (z["gap"][b] < z["gap"][a]) & active,
        clear * z["align"][a],
        seen * z["align"][a],
        ~live,
    ]
    grouped = np.zeros((len(g), paired.shape[1]))
    np.add.at(grouped, a, paired)
    late["peer"] = np.c_[late["lock"], grouped]


def recalibrate(x, y):
    # An a priori 3.5% baseline with weak regularization to anchor
    # the shape on panels with few returns.
    theta = np.zeros(x.shape[1])
    theta[:2] = [-3.3, 1]
    anchor = theta.copy()
    reg = np.diag([1, 4] + [8] * (len(theta) - 2))
    for _ in range(12):
        p = expit(x @ theta)
        cur = x.T @ (p - y) + reg @ (theta - anchor)
        change = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + reg, cur)
        theta -= change
        if abs(change).max() < 1e-7:
            break
    return theta


def inner(z, features, eligible, split):
    d = z["group"]
    f = z["f"]
    n = d.max() + 1
    series = pd.factorize(f.series, sort=True)[0]
    label = np.zeros(n, int)
    label[d] = series % 3
    assert ((series % 3) == label[d]).all()
    train = []
    for tr, te in z["folds"][split]:
        assert not (tr & te).any()
        for k in range(3):
            sub, valid = tr & (label != k), tr & (label == k)
            assert (sub | valid).sum() == tr.sum() and not (sub & valid).any()
            train.append((sub, valid))

    # Cache training moments once per demo for re-use across outer/inner fits.
    def projected(x, active):
        reg = 95 * np.eye(x.shape[1])
        reg[0, 0] = 0
        blocks = [np.flatnonzero((d == k) & active) for k in range(n)]
        xx = np.stack([x[a].T @ x[a] for a in blocks])
        xy = np.stack([x[a].T @ z["event"][a] for a in blocks])
        out = np.zeros((len(train) // 3, len(d)))
        for j, (fit, val) in enumerate(train):
            coef = np.linalg.solve(xx[fit].sum(0) + reg, xy[fit].sum(0))
            v = val[d]
            out[j // 3, v] = x[v] @ coef
        return out

    return [projected(x, k) for x, k in zip(features, eligible, strict=True)]


def assignment_laws(z, early=False):
    # Secondary sensitivity after comparing the initial rankers with
    # nearest-to-ally. Conditional multinomial logit on entire sets of
    # two to four available teammates. Never fit on held sets.
    live = np.ones(len(z["g"]), bool) if early else z["active"]
    g = z["g"]
    k = z["n"]
    ids = np.flatnonzero(live)
    width = int(total(z, live).max())
    slot_idx = np.full((k, width), -1, int)
    for w, a in enumerate(np.split(ids[np.argsort(g[ids])], np.cumsum(total(z, live).astype(int))[:-1])):
        slot_idx[w, : len(a)] = a
    valid = slot_idx >= 0
    assert (g[slot_idx[valid]] == np.where(valid)[0]).all()
    hit, yes = first(z, z["hit"], live)
    label = hit[slot_idx] * valid
    mask = yes & (valid.sum(1) >= 2)
    demo = z["group"][z["idx"]]
    near = z["near"]
    first_pose = z["face"][:, 0]
    current = z["face"][:, 0 if early else 38]
    closest = np.zeros(k)
    np.maximum.at(closest, g[live], near[live])
    distance = np.c_[near, near * near, np.log(np.clip(near, 0.005, 1)) / 3, closest[g] == near]
    wounded = angle(z["other"][:, 0, :2] - current[:, :2])
    gun = first_pose[:, 3] + z["cue"]
    motion = current[:, :2] - first_pose[:, :2]
    approach = (norm(z["other"][:, 0, :2] - first_pose[:, :2]) - norm(z["other"][:, 0, :2] - current[:, :2])) / 125
    common = np.c_[
        distance,
        approach,
        norm(motion) / 125,
        cosine(angle(motion) - gun) * norm(motion) / 125,
        cosine(current[:, 3] - wounded),
        cosine(first_pose[:, 3] - wounded),
        cosine(gun - wounded),
        cosine(z["cue"]),
        current[:, 14] > 0,
        current[:, 8] <= 0,
        current[:, 9],
        current[:, 10],
        np.abs(wrap(current[:, 3] - first_pose[:, 3])) / 120,
    ]

    def cue(yaw):
        gap = abs(wrap(yaw - gun))
        return np.c_[common, cosine(gap), np.exp(-gap / 25), gap <= 25, gap <= 45]

    choices = dict(distance=distance)
    if not early:
        choices.update(geometry=common, pose=cue(current[:, 3]), old_pose=cue(z["face"][:, 16, 3]))

    def probability(x, beta, available):
        score = np.where(available, x @ beta, -1e6)
        q = np.exp(score - np.max(score, axis=1, keepdims=True)) * available
        return q / np.clip(q.sum(1, keepdims=True), 1, None)

    out = {}
    for name, form in choices.items():
        xf = form[slot_idx].astype(float)
        penalty = 2 * np.eye(xf.shape[-1])
        for split, folds in z["folds"].items():
            result = np.zeros(len(live))
            for tr, te in folds:
                use = tr[demo] & mask
                x = xf[use]
                y = label[use]
                beta = np.zeros(x.shape[-1])
                for _ in range(12):
                    prob = probability(x, beta, valid[use])
                    weighted = x * prob[:, :, None]
                    mu = weighted.sum(1)
                    hess = np.einsum("nti,ntj->ij", weighted, x) - mu.T @ mu
                    grad = np.einsum("nt,nti->i", prob - y, x)
                    step = np.linalg.solve(hess + penalty, grad + penalty @ beta)
                    beta -= step
                    if np.max(abs(step)) < 1e-7:
                        break
                test = te[demo]
                V = valid[test]
                new = probability(xf[test], beta, V)
                result[slot_idx[test][V]] = new[V]
            np.testing.assert_allclose(total(z, result), valid.any(1).astype(float), atol=1e-9)
            out.setdefault(split, {})[name] = result
    return out


def fit(z):
    early = design(z, 0)["travel"]
    late = design(z, 38)
    augment(z, late)
    all_rows = np.ones(len(z["r"]), bool)
    m = z["active"]
    g = z["group"]
    res = {s: {} for s in z["folds"]}
    raw = {s: {} for s in z["folds"]}
    for name in ("early", "travel", "lock", "shift", "peer", "oracle", "stale", "blind"):
        x = early if name == "early" else late[name]
        fit = all_rows if name == "early" else m
        assert np.isfinite(x).all()
        pred = ridge(x, z["event"][:, None].astype(float), fit, g, z["folds"], 95, True)
        for split, y in pred.items():
            res[split][name] = y[:, 0].clip(0, 1)
            raw[split][name] = y[:, 0]
    # Keep the signed residual score during calibration, clip only raw
    # forecasts used directly as probabilities.
    laws = assignment_laws(z)
    origin = assignment_laws(z, True)

    def transform(v):
        return np.arcsinh(v / 0.03) - np.arcsinh(1)

    def matrix(a, b, key):
        if key == "initial":
            a, b = b, a
        common = np.c_[np.ones(len(a)), transform(b)]
        return np.c_[common, transform(a)] if key == "history" else common

    for split, models in res.items():
        old, now = inner(z, [early, late["lock"]], [all_rows, m], split)
        for key in ("initial", "cal", "history"):
            p = np.zeros(len(g))
            for i, (tr, te) in enumerate(z["folds"][split]):
                keep = tr[g] & (all_rows if key == "initial" else m)
                beta = recalibrate(matrix(old[i], now[i], key)[keep], z["event"][keep])
                u = te[g]
                p[u] = expit(matrix(raw[split]["early"][u], raw[split]["lock"][u], key) @ beta)
            models[key] = p
        any_hit = 1 - np.exp(total(z, m * np.log1p(-models["history"].clip(max=0.999999))))
        models["resolve"] = laws[split]["pose"] * any_hit[z["g"]]
        models["range"] = laws[split]["distance"] * any_hit[z["g"]]
        initial = 1 - np.exp(total(z, np.log1p(-models["initial"].clip(max=0.999999))))
        models["start"] = origin[split]["distance"] * initial[z["g"]]
    return res, laws


def add(rows, f, meta, m, err, base):
    if not m.any():
        return
    delta = (base - err)[m]
    sub = f.iloc[m]
    rows.append(
        dict(
            **meta,
            n=m.sum(),
            loss=err[m].mean(),
            old=base[m].mean(),
            gain=delta.mean(),
            demos=sub[["series", "demo"]].drop_duplicates().shape[0],
            **stats(sub, delta),
        )
    )


def personal(z, rows, split, scores):
    m = z["active"]
    y = z["event"]
    checks = [("lock", k) for k in ("early", "travel", "stale", "shift")]
    checks.extend([("peer", "lock"), ("oracle", "lock")])
    checks.extend(
        [
            ("initial", "early"),
            ("cal", "lock"),
            ("history", "cal"),
            ("history", "lock"),
            ("resolve", "history"),
            ("resolve", "range"),
            ("resolve", "lock"),
            ("start", "initial"),
            ("start", "early"),
        ]
    )
    for a, b in checks:
        p, q = scores[a], scores[b]
        use = np.ones_like(m) if a in ("initial", "start") else m
        add(
            rows,
            z["f"],
            dict(scope="helper", split=split, model=a, ref=b, events=y[use].sum(), expected=p[use].sum()),
            use,
            (p - y) ** 2,
            (q - y) ** 2,
        )


def assignment(z, rows, split, scores, laws):
    g = z["g"]
    m = z["active"]
    card = total(z, m)
    multi = card >= 2

    # Normalize all original response probabilities within the same
    # available candidate set. Null probability held fixed across methods.
    def share(p):
        w = m * (p + 0.005)
        return w / np.maximum(total(z, w)[g], 0.005)

    weight = {k: share(p) for k, p in scores.items()}
    weight.update(uniform=share(np.zeros(len(m))), near=share(z["near"]), angle=share(np.exp(-z["gap"] / 25)))
    weight.update(laws)
    mass = 1 - np.exp(total(z, m * np.log1p(-scores["travel"].clip(max=0.999999))))
    for task, event in dict(hit=z["hit"], trade=np.where(z["trade"], z["killed"], 999), fire=z["shot"]).items():
        y, occur = first(z, event, m)
        scopes = ("given", "full") if task == "hit" else ("given",)
        for scope in scopes:
            risk = multi & occur if scope == "given" else multi

            def metrics(w, y=y, occur=occur, scope=scope):
                pick = select(z, w, m)
                right = y[pick] * (pick >= 0)
                if scope == "given":
                    loss = total(z, (y - w) ** 2)
                else:
                    loss = total(z, (y - w * mass[g]) ** 2) + (mass - occur) ** 2
                return right, loss

            checks = [("lock", a) for a in ("early", "travel", "shift", "stale", "uniform", "near", "angle")]
            checks.extend([("peer", "lock"), ("oracle", "lock")])
            if task == "hit":
                checks.extend([("history", "lock"), ("cal", "lock")])
            checks.extend([("pose", v) for v in ("lock", "old_pose", "distance", "geometry", "history")])
            for a, b in checks:
                if task != "hit" and (split != "strict" or b not in ("early", "travel", "shift", "lock", "geometry")):
                    continue
                if split != "strict" and b not in ("travel", "shift", "lock", "geometry", "distance"):
                    continue
                hit, err = metrics(weight[a])
                prev, base = metrics(weight[b])
                tally = dict(
                    events=occur[risk].sum(),
                    top=hit[risk].sum(),
                    other=prev[risk].sum(),
                    more=(hit[risk] > prev[risk]).sum(),
                    less=(hit[risk] < prev[risk]).sum(),
                )
                add(
                    rows,
                    z["wound"],
                    dict(scope=scope + "_" + task, split=split, model=a, ref=b, **tally),
                    risk,
                    err,
                    base,
                )
    if split != "strict":
        return
    # Wound-level diagnostics on clustered responders. Test for actual
    # synchronization rather than inferring shared action from alignment.
    number = total(z, m & z["event"])
    aligned = total(z, m & z["align"])
    active = total(z, m & (z["shot"] <= 128))
    traded = total(z, m & z["trade"])
    cal = scores["history"] * m
    none = np.exp(total(z, np.log1p(-cal.clip(max=0.999999))))
    multiple = 1 - none * (1 + total(z, cal / (1 - cal).clip(min=0.000001)))
    for name, cond in dict(
        single=card == 1,
        all=multi,
        none=multi & (aligned == 0),
        one=multi & (aligned == 1),
        more=multi & (aligned >= 2),
        fresh=multi & (total(z, m & z["fresh"]) > 0),
    ).items():
        if not cond.any():
            continue
        mask = cond[g] & m
        count = number[cond] >= 1
        rows.append(
            dict(
                scope="wound",
                model=name,
                n=cond.sum(),
                helpers=mask.sum(),
                events=count.sum(),
                expected=(1 - none[cond]).sum(),
                both=(number[cond] >= 2).sum(),
                exp_both=multiple[cond].sum(),
                trade=(traded[cond] >= 1).sum(),
                two_fire=(active[cond] >= 2).sum(),
                **stats(z["wound"].iloc[cond], count.astype(float)),
            )
        )
    # A per-wound contrast in cases with at least one aligned and one
    # unaligned helper. Keep non-responses and equal credit for each wound.
    discord = multi & (aligned > 0) & (aligned < card)
    for label, y in dict(hit=z["event"], trade=z["trade"], fire=z["shot"] <= 128).items():

        def difference(v):
            yes = total(z, v * (m & z["align"])) / np.maximum(1, aligned)
            no = total(z, v * (m & ~z["align"])) / np.maximum(1, card - aligned)
            return yes, no

        for ref in ("raw", "early", "travel", "lock", "oracle") if label == "hit" else ("raw",):
            result = y.astype(float) if ref == "raw" else y - scores[ref]
            pos, neg = difference(result)
            add(rows, z["wound"], dict(scope="contrast_" + label, model="aligned", ref=ref), discord, neg, pos)


def renewed(z, rows, split, scores):
    i = select(z, scores["start"], np.ones_like(z["active"]))
    y = z["event"][i]
    keep = z["first"] & z["active"][i] & (scores["start"][i] >= 0.15)
    for name in ("start", "history", "range"):
        f = scores[name][i]
        u = scores["resolve"][i]
        add(
            rows,
            z["wound"],
            dict(
                scope="renew",
                split=split,
                model="resolve",
                ref=name,
                events=y[keep].sum(),
                prior=f[keep].sum(),
                expected=u[keep].sum(),
            ),
            keep,
            (u - y) ** 2,
            (f - y) ** 2,
        )
    for label, valid in [("hold", keep & (u >= 0.15)), ("drop", keep & (u < 0.15))]:
        hit = y & valid
        old = scores["start"][i]
        rows.append(
            dict(
                scope=label,
                split=split,
                model="resolve",
                n=valid.sum(),
                events=hit.sum(),
                prior=old[valid].sum(),
                expected=u[valid].sum(),
                first_hp=med(z["hit"][i[hit]] - 38),
                first_fire=med(z["shot"][i[hit]] - 38),
                trade=(z["trade"][i] & valid).sum(),
                **stats(z["wound"].iloc[valid], y[valid].astype(float)),
            )
        )


def synchrony(z, rows):
    # Descriptive matched timing. Include all pairs of helpers observed
    # firing. Give exactly one unit per wound, split over its fired pairs.
    g = z["g"]
    active = z["active"] & (z["shot"] <= 128)
    a, b = np.where(
        (g[:, None] == g[None, :]) & (z["actor"][:, None] < z["actor"][None, :]) & active[:, None] & active[None, :]
    )
    rate = np.bincount(g[a], minlength=z["n"])
    wound = rate > 0
    series = z["f"].series.to_numpy()
    dead = z["other"][:, 38, 5] <= 0
    key = np.flatnonzero(active)

    def reference(left, right, margin):
        valid = (
            (series[key, None] != series[right])
            & (dead[key, None] == dead[right])
            & (z["align"][key, None] == z["align"][right])
        )
        close = abs(z["shot"][key, None] - z["shot"][left]) <= margin
        assert valid.any(0).all()
        return (valid & close).sum(0) / valid.sum(0)

    def pack(x):
        return np.bincount(g[a], weights=x, minlength=z["n"]) / np.maximum(rate, 1)

    aligned = total(z, z["align"] & z["active"])
    for margin in (8, 16):
        expected = pack((reference(a, b, margin) + reference(b, a, margin)) / 2)
        observed = pack(abs(z["shot"][a] - z["shot"][b]) <= margin)
        for label, use in dict(all=wound, dual=wound & (aligned >= 2), other=wound & (aligned < 2)).items():
            add(
                rows,
                z["wound"],
                dict(
                    scope="synchrony",
                    model=label,
                    ref="other_series",
                    cut=margin,
                    events=observed[use].sum(),
                    expected=expected[use].sum(),
                ),
                use,
                expected,
                observed,
            )


def watches(z, rows, bank):
    q = z["active"]
    y = z["event"]
    first_round = z["first"]

    def record(model, scope, actor, clock, p, allowed):
        mask = allowed & (actor >= 0)
        if not mask.any():
            return
        a = actor[mask]
        correct = y[a]
        ok = a[correct]
        lead = z["hit"][ok] - clock[mask][correct]
        delay = z["shot"][ok] - clock[mask][correct]
        assert (lead > 0).all() and (delay > 0).all()
        rows.append(
            dict(
                scope=scope,
                model=model,
                n=len(a),
                events=correct.sum(),
                expected=p[mask].sum(),
                trade=z["trade"][a].sum(),
                long_hp=(lead >= 64).sum(),
                long=((lead >= 64) & (delay >= 64) & (lead >= delay)).sum(),
                first_fire=med(delay),
                first_hp=med(lead),
                late=(clock[mask] > 0).sum(),
                **stats(z["wound"].iloc[mask], correct.astype(float)),
            )
        )

    audit = None
    for mode, key, updated in [
        ("plain", "early", "lock"),
        ("calibrated", "initial", "history"),
        ("control", "early", "travel"),
        ("resolve", "initial", "resolve"),
        ("watch", "start", "resolve"),
        ("range", "start", "range"),
    ]:
        old = bank[key]
        new = bank[updated]
        i = select(z, old, np.ones_like(q))
        j = select(z, new, q)
        assert (i >= 0).all()
        early = old[i] >= 0.15
        later = (j >= 0) & (new[j] >= 0.15)
        finished = early & ~q[i]
        sustained = early & q[i] & (new[i] >= 0.15)
        dropped = early & q[i] & ~sustained
        stay = early & (j == i) & later
        revised = early & q[i] & (i != j) & later
        replaced = early & q[i] & ~later
        assert np.array_equal(early, finished | stay | revised | replaced)
        t0 = np.zeros(len(i), int)
        t1 = t0 + 38
        for tag, act, clock, p, allow in [
            ("early", i, t0, old[i], early),
            ("wait", j, t1, new[j], later),
            ("spent", i, t0, old[i], finished),
            ("held", i, t1, new[i], sustained),
            ("withdraw", i, t0, old[i], dropped),
            ("keep", i, t0, np.where(sustained, new[i], old[i]), finished | sustained),
            ("replaced", i, t0, old[i], revised),
            ("replacement", j, t1, new[j], revised),
            ("cancel", i, t0, old[i], replaced),
            ("fresh", j, t1, new[j], ~early & later),
            ("same", i, t1, new[i], stay),
            (
                "switch",
                np.where(finished, i, j),
                np.where(finished | stay, 0, 38),
                np.where(finished, old[i], new[j]),
                finished | stay | revised,
            ),
            (
                "new",
                np.where(finished, i, j),
                np.where(finished | stay, 0, 38),
                np.where(finished, old[i], new[j]),
                finished | later,
            ),
            ("first_contact", i, t0, old[i], early | (~early & later)),
        ]:
            if tag == "first_contact":
                act = np.where(early, i, j)
                clock = np.where(early, 0, 38)
                p = np.where(early, old[i], new[j])
            record(mode, tag, act, clock, p, allow & first_round)
        # On the same still-quiet initial calls, compare updating the
        # prediction of that player with preserving the original odds.
        for cut in (0.10, 0.15, 0.20):
            test = first_round & (old[i] >= cut) & q[i]
            add(
                rows,
                z["wound"],
                dict(
                    scope="same_call",
                    model=mode,
                    ref=key,
                    cut=cut,
                    events=y[i][test].sum(),
                    expected=new[i][test].sum(),
                    prior=old[i][test].sum(),
                ),
                test,
                (new[i] - y[i]) ** 2,
                (old[i] - y[i]) ** 2,
            )
        # Matched unrestricted assignment to all eligible wounds. The
        # time-zero selector has no access to +38, even for filtering.
        common = (j >= 0) & first_round
        for tag, actor, clock, prob in [("common_early", i, t0, old[i]), ("common_new", j, t1, new[j])]:
            record(mode, tag, actor, clock, prob, common)
        if mode == "plain":
            audit = (i, j, early, later, revised, replaced, stay)
    examples(z, bank, *audit)


def examples(z, bank, i, j, early, later, revised, replaced, stay):
    first_round = z["first"]
    y = z["event"]
    q = z["active"]
    switch = early & q[i] & (i != j) & (j >= 0)
    multi = total(z, q) >= 2
    g = z["g"]
    p = bank["lock"]
    lead = z["shot"][j] - 38
    for tag, mask in dict(
        high=stay & multi & y[j],
        fresh=~early & later & y[j] & multi,
        replace=revised & y[j] & ~y[i],
        rescue=switch & y[j] & ~y[i],
        withdraw=replaced & y[i],
        error=later & multi & ~y[j] & y[i],
        trade=later & z["trade"][j] & multi,
        miss=~early & later & multi & ~y[j],
    ).items():
        ix = np.flatnonzero(mask & first_round)
        if not len(ix):
            continue
        k = ix[np.argmax((p[j] + 0.04 * (lead >= 32) + 0.04 * z["trade"][j])[ix])]
        a = i[k]
        row = z["wound"].iloc[k]
        print(
            tag,
            row.demo,
            row["round"],
            "r,t",
            z["r"][a],
            z["tick"][a],
            "victim shooter",
            slot(z["ally"][a]),
            slot(z["attacker"][a]),
            "initial updated",
            slot(z["actor"][a]),
            slot(z["actor"][j[k]]),
            flush=True,
        )
        for who in np.flatnonzero(g == k):
            print(
                " ",
                slot(z["actor"][who]),
                "eligible",
                q[who],
                "gap",
                round(float(z["gap"][who]), 1),
                "old travel lock history resolve start",
                np.round([bank[b][who] for b in ("early", "travel", "lock", "history", "resolve", "start")], 4),
                "fire hp kill fell died",
                *[z[h][who] for h in ("shot", "hit", "killed", "victim_fell", "lost")],
                flush=True,
            )


def main():
    z = grouping(prepare())
    rows = []
    predictions, laws = fit(z)
    for split, scores in predictions.items():
        personal(z, rows, split, scores)
        renewed(z, rows, split, scores)
        assignment(z, rows, split, scores, laws[split])
    synchrony(z, rows)
    watches(z, rows, predictions["strict"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "peridotcue.csv", index=False, float_format="%.10g")
    print(
        df[(df.scope == "given_hit") & (df.ref == "travel")].dropna(axis=1, how="all").to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
