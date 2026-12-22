"""Clinozoisite. Can anonymous prior bursts identify a wound source?

Decision at the end of a fresh nonlethal gun-injury tick. Use the
26,280 quiet helper opportunities of Andalusite. Each potential helper
did not fire or receive damage over -31..0 and has no potential enemy
screen at impact. Friendly telemetry, wound and current pose known.
No future survival or action filters. Strict excludes teams, event and
map. Teams and maps refit on overlapping development data. Intervals
resample whole series with fixed predictions. Both reserves stay closed.

Primary before scoring. Given at least one prior anonymous report in
ticks -24..-1, assign probability to which 30-degree sector contained
the most recent reported shot by the actual injurer over those ticks,
or none. Sum Brier across sectors and none. This is retrospective source
attribution at a known injury, not a prediction that a wound will occur.
Score helpers equally. All earlier pulses remain anonymous. An opponent
is never identified at inference. Use sectors relative to the helper's
impact yaw, interpolating positions from poses no later than impact.
Co-tick gunfire by another friendly within 2000 game units suppresses
the entire tick, as if subtracting friendly timestamps. Broad report
radius 2000 units, close 600 units. These are idealized emission proxies.
There are no audio samples, awareness, intent or communication labels.

Strict comparison of Beat against Age. Both see per-sector counts, close
flags, geometry relative to the wounded teammate, saturated indicators
of age of latest report and of preceding gap separately, plus a bit for
ANY nearby discharge on the injury tick. Neither sees current bearings.
Beat adds whether a burst in the sector would be due at the wound tick
if repeated 4..15 ticks apart. Earlier pulses used for gaps extend back
to -48. The two newest shots can originate from different players.
Fit conditional logits over candidate sectors with the unreported option
fixed at zero logit. Use bounded iterations and fixed ridge penalty.
Source scores are estimated separately from the behavioral targets.

Other analyses exploratory. Early and Late move the expected firing
tick back or forward three ticks. Wrong uses another sector's firing
clock if available, otherwise the Late placebo. Live and Update add
current broad report sectors to Age and Beat after the same mask.
Range and Bound include true attacker proximity for a spectator-only
control, with no true direction. Early and Late can each encode part
of the timing relation. Drift moves the expected tick randomly by three ticks. Higher gain means
smaller Brier. Calibration scores use the strongest non-null sector. Multiple
uses at least two candidate sectors and Conflict requires 60-degree
separation. Busy has at least two shots in one candidate sector over
the 48 ticks. Silent does not see a current broad gun report.

Present scores prior ownership vs none. Choice conditions evaluation on
a known prior report and at least two candidates. This conditional score
is a diagnostic, never a filter at prediction. Examples are retrospective.

Behavioral fits start from the Andalusite Pulse baseline. Use the
current and previous anonymous reports, including current broad
direction, and direct deterministic phase features. No fitting to
held predictions. Mirror randomly reflects half the signed effects.
Peer reassigns timing to another helper. Sign forecasts the first sharp
>=25 degree turn by +32 at +8 tick sample times, plus, minus or none. Face requires
a sharp turn ending within 30 degrees of the frozen wound direction,
reducing error by at least 20 degrees, before first shot. First and
Useful require personal first fire in +32..96, Useful also needs damage
to the attacker at or after that shot. Hit is damage to that attacker.
Safe also requires survival. Trade needs the attacker's gun kill of
the wounded teammate and then this helper's gun kill of the attacker,
with helper survival. All stop at +128 or earlier round end. Win is the
victim side's round result. Re-fire and re-hit are forward targets for
the same attacker during +1..8 and +1..16 respectively. Re-hit requires
opposing gun HP on the same wounded teammate. They are weighted by
helper opportunities with repeated wounds. Examples use one-based slots.

Exploratory after the primary fits. Gear includes spectator-only team
health, equipment, armor and counts plus attacker state and proximity.
Armed adds the anonymous history, Rich also adds phase. To measure
the value of recovering a previous shooter's bearing, a separate
response model fits only to true prior attribution in training. At
evaluation average the linear responses across the outer held sector
probabilities before clipping. Infer and Chain use Age and Beat.
Inline and Fresh add current sector evidence with Live and Update.
Teacher instead uses the true prior sector at test for diagnosis.
Direct Age is the same prior activity block without the teacher.
Keep every eligible helper, including those with no prior sectors.
In behavioral models Recent uses latest age bins and counts. Gap
adds prior inter-shot interval bands with no interaction. Rhythm also
includes the due indicators. All have the same broad sector alignment.
Age uses a smaller set than Gap and lacks explicit count controls.

Descriptive Tempo compares fast gaps of 4..7 ticks to slower 8..15.
Use one candidate sector, at least two pulses, no source identity.
Match latest age bins, counts, co-tick sector, broad yaw magnitude,
and spectator range band. Funding additionally matches attacker gear.
Within each stratum weight by fast times slow count divided by total.
Recompute overlap after resampling series. Contrast is a rate difference.
Net sign means turn direction toward the prior sector minus
opposite, counting no turn or an axial sector as zero. A matched contrast
cannot establish a causal effect. All estimates are development only.
"""

import numpy as np
import pandas as pd
from andalusitecue16 import foundation_block, labels
from epidotecue16 import angle, norm
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import cosine, sine, wrap
from onyxcue16 import alerts
from peonycue16 import slot
from scipy.optimize import minimize
from zirconolitecue16 import load, partial_ridge


def extract(t, c):
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e, :6]
        off = a["off"][:6]
        assert off[0] == -64 and off[-1] == 0
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    ev = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    age = t["tick"][u] - ev[pos, 1]
    ok = (age >= 0) & (age <= 55)
    src = ev[pos[ok], 2]
    u, age = u[ok], age[ok]
    g = c["g"]
    n = t["size"][u]
    j = np.repeat(np.arange(len(u)), n)
    i = t["begin"][u[j]] + np.arange(len(j)) - (n.cumsum() - n)[j]
    assert np.all(g[i] == u[j])
    rec = c["j"][i]
    right = off.searchsorted(-age[j])
    left = right - 1
    alpha = ((-age[j] - off[left]) / (off[right] - off[left]))[:, None]

    def at(actor):
        return x[u[j], left, actor, :3] * (1 - alpha) + x[u[j], right, actor, :3] * alpha

    delta = at(src[j]) - at(rec)
    radius = norm(delta)
    dt = age[j]
    friend = (src[j] // 5) == (rec // 5)
    other = src[j] != rec

    n = len(g)
    inrange = (radius <= 2000) & other
    masked = np.zeros((n, 56), bool)
    m = inrange & friend
    masked[i[m], dt[m]] = True
    seen = inrange & ~masked[i, dt] & (dt <= 48)
    assert not friend[seen].any()
    sec = ((angle(delta) - c["yaw"][i] + 15) // 30).astype(int) % 12
    # Only anonymous occupancy reaches inference.
    events = np.zeros((n, 12, 49), bool)
    events[i[seen], sec[seen], dt[seen]] = True
    near = seen & (radius <= 600)
    close = np.zeros_like(events)
    close[i[near], sec[near], dt[near]] = True
    pulse = np.zeros(n, bool)
    pulse[i[other & (dt == 0) & (radius <= 600)]] = True
    assert pulse[c["ok"]].sum() == 3217
    c["pulse"] = pulse
    c["live"] = events[:, :, 0]
    c["close"] = close
    c["sound"] = events
    c["mask"] = masked
    # Labels and diagnostics only. Neither emitter names nor positions
    # are passed to the fitted models.
    k = t["k"][g]
    matches = seen & (k[i] == src[j]) & (dt > 0) & (dt <= 24)
    code = np.full(n, 9999, int)
    np.minimum.at(code, i[matches], dt[matches] * 12 + sec[matches])
    c["source"] = np.where(code < 9999, code % 12, 12)
    c["source_age"] = np.where(code < 9999, code // 12, 999)
    distance = norm(x[g, -1, k, :3] - x[g, -1, c["j"], :3])
    c["range"] = distance
    # Privileged spectator-only controls.
    q = x[:, -1]
    live = q[:, :, 5] > 0
    ally = np.arange(10) // 5 == t["v"][:, None] // 5

    def roster(mask):
        return np.c_[
            mask.sum(1),
            (mask * (q[:, :, 5] / 100)).sum(1),
            (mask * (q[:, :, 6] / 100)).sum(1),
            (mask * (q[:, :, 7] / 4000)).sum(1),
            (mask & (q[:, :, 7] > 2600)).sum(1),
        ]

    actor = q[np.arange(len(q)), t["k"]]
    c["gear"] = np.c_[
        roster(live & ally),
        roster(live & ~ally),
        actor[:, 5] / 100,
        actor[:, 6] / 100,
        actor[:, 7] / 4000,
        actor[:, 8] / 30,
        actor[:, 9],
        actor[:, 10],
    ][g]
    return raw


def outcomes(t, c, raw):
    y = labels(c)
    idx, stop = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    num = stop - idx
    u = np.repeat(np.arange(len(num)), num)
    q = np.arange(len(u)) + (idx - num.cumsum() + num)[u]
    dt = raw[q, 1] - t["tick"][u]
    keep = (dt > 0) & (dt <= 16) & (raw[q, 2] == t["k"][u]) & (raw[q, 4] == 1)

    def first(m):
        selected = keep & m
        when = np.full(len(idx), 999)
        np.minimum.at(when, u[selected], dt[selected])
        return when[c["g"]]

    c["refire_at"] = first(raw[q, 5] == 2)
    c["rehit_at"] = first((raw[q, 5] == 0) & (raw[q, 3] == t["v"][u]) & (raw[q, 6] > 0))
    y.update(
        refire=c["refire_at"] <= 8,
        rehit=c["rehit_at"] <= 16,
        plus=c["turn"] > 0,
        minus=c["turn"] < 0,
        steady=c["turn"] == 0,
    )
    return y


def phase(age, gap, prev, shift=0):
    due = age + shift - gap
    valid = (gap >= 4) & (gap <= 15)
    repeated = valid & (abs(gap - prev) <= 1)
    now = valid & (abs(due) <= 1)
    return np.c_[
        valid & (due == 0),
        now,
        valid & (abs(due) == 2),
        valid & (due > 2),
        valid & (due < -2),
        repeated,
        now & repeated,
        now & (gap <= 7),
        now & (gap >= 9),
    ]


def candidates(t, c):
    report = c["sound"]
    use = report[:, :, 1:25].any(2)
    i, s = np.where(use & c["ok"][:, None])
    count = use.sum(1)
    contacts = report[i, s, 1:]
    near = c["close"][i, s, 1:]
    clocks = np.sort(np.where(contacts, np.arange(1, 49), 99), axis=1)
    a, b, d = clocks[:, :3].T
    gap = np.where(b < 99, b - a, 99)
    prev = np.where(d < 99, d - b, 99)
    f = np.arange(len(i))
    assert (a <= 24).all()
    latest_near = near[f, a - 1]
    n = len(count)
    active = count[i] > 1
    offset = np.where((f + 1 < n * 12) & (i == np.roll(i, -1)), 1, 1 - count[i])
    wrong = np.where(active, f + offset, f)
    assert (i[wrong] == i).all()
    conflict = np.logical_or.reduce([(use & np.roll(use, d, axis=1)).any(1) for d in range(2, 7)])
    busy = np.zeros(n, bool)
    busy[i[b < 99]] = True
    # Reconstruct the teammate's rough line using only friendly poses.
    g = c["g"][i]
    loc = c["p"][i, 5]
    hurt = t["anchor"][g]
    dist = norm(hurt[:, :3] - loc[:, :3])
    toward = angle(hurt[:, :2] - loc[:, :2])
    yaw = c["yaw"][i] + s * 30
    angle_to = abs(wrap(yaw - toward))
    eye = np.c_[cosine(hurt[:, 3]), sine(hurt[:, 3])]
    pose = hurt[:, :2] - loc[:, :2]
    projected = np.column_stack([np.exp(-abs(wrap(yaw - angle(pose + gap * eye))) / 20) for gap in [100, 450, 1000]])
    pulse = c["pulse"][i]
    age = np.eye(24)[a - 1]
    spaces = np.eye(16)[gap.clip(1, 16) - 1]
    last = np.full(n, 999)
    np.minimum.at(last, i, a)
    close = contacts[:, :24].sum(1)
    align = cosine(angle_to)
    base = np.c_[
        np.ones(len(i)),
        age,
        spaces,
        (b < 99),
        (d < 99),
        a == last[i],
        close.clip(max=4),
        active,
        count[i] / 3,
        angle_to / 180,
        np.exp(-angle_to / 24),
        np.exp(-dist / 600),
        cosine(yaw - c["yaw"][i]),
        projected,
        latest_near,
        near.any(1),
        pulse,
        latest_near == pulse,
        pulse * align,
        c["mask"][i, 1:9].any(1),
    ]
    live = c["live"]
    here = live[i, s]
    around = live[i, (s + 1) % 12] | live[i, s - 1]
    current = np.c_[here, around, live[i].any(1), c["close"][i, s, 0], here * latest_near]
    direct = np.c_[c["range"][i] <= 600, np.exp(-c["range"][i] / 800), latest_near == (c["range"][i] <= 600)]
    beat = phase(a, gap, prev)
    recent = phase(a, gap, prev, shift=-3)
    late = phase(a, gap, prev, shift=3)
    # Fall back to the time-shift placebo when no competing sector exists.
    swap = phase(a, gap[wrong], prev[wrong])
    swap[~active] = late[~active]
    drift = phase(a, gap, prev, shift=np.random.default_rng(711).choice([-3, 3], len(i)))
    forms = dict(
        drift=np.c_[base, drift],
        age=base,
        beat=np.c_[base, beat],
        early=np.c_[base, recent],
        late=np.c_[base, late],
        wrong=np.c_[base, swap],
        live=np.c_[base, current],
        update=np.c_[base, current, beat],
        range=np.c_[base, direct],
        bound=np.c_[base, direct, beat],
    )
    c.update(count=count, conflict=conflict, busy=busy, has=use)
    c["due"] = np.zeros(n, bool)
    c["brief"] = np.zeros(n, bool)
    c["brief"][i[(gap >= 4) & (gap <= 7)]] = True
    c["due"][i[beat[:, 1]]] = True
    c["first"] = last
    return dict(i=i, s=s, a=a, gap=gap, prev=prev, beat=beat, swap=swap, late=late, forms=forms)


def source(t, c, cand):
    from scipy.sparse import csr_matrix

    i, s = cand["i"], cand["s"]
    lab = (c["source"][i] == s).astype(float)
    assert lab.sum() == ((c["source"] < 12) & c["ok"]).sum()
    demos = t["group"][c["g"][i]]
    n = len(c["ok"])
    results = {split: {} for split in t["folds"]}
    for name, mat in cand["forms"].items():
        design = csr_matrix(mat)
        for split, folds in t["folds"].items():
            if split != "strict" and name not in {"age", "beat", "live", "update"}:
                continue
            pred = np.zeros((n, 13))
            pred[:, 12] = 1
            for tr, te in folds:
                fit = tr[demos]
                test = te[demos]
                if not test.any():
                    continue
                x = design[fit]
                xt = x.T
                gr = i[fit]
                ids = np.unique(gr)
                xy = xt @ lab[fit]

                # Penalized choice of one observed bearing versus no
                # prior pulse from the wound source. Null logit zero.
                def fun(w, x=x, xt=xt, gr=gr, ids=ids, xy=xy):
                    v = np.exp(x @ w)
                    den = 1 + np.bincount(gr, weights=v, minlength=n)
                    loss = np.log(den[ids]).sum() - w @ xy + 2 * (w @ w)
                    return loss, xt @ (v / den[gr]) - xy + 4 * w

                opt = minimize(
                    fun, np.zeros(mat.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=22, ftol=1e-9)
                )
                pred[i[test], s[test]] = np.exp(mat[test] @ opt.x)
            assert (pred[i, s] > 0).all()
            pred /= pred.sum(1, keepdims=True)
            results[split][name] = pred
            print(
                name,
                split,
                np.round(((pred - np.eye(13)[c["source"]]) ** 2).sum(1)[c["ok"] & (c["count"] > 0)].mean(), 6),
                flush=True,
            )
    return results


def behaviors(t, c, cand, truth, dist):
    shared, ctx = foundation_block(t, c)
    n = len(shared)
    i, s = cand["i"], cand["s"]
    a = cand["a"]
    gap = cand["gap"]
    b = cand["beat"]
    close = c["close"][i, s, a]
    now = c["live"][i, s]
    beta = s * 30

    def pool(amp):
        ans = np.zeros((n, 7))
        np.add.at(
            ans,
            i,
            amp[:, None]
            * np.c_[
                np.ones(len(i)), sine(beta), cosine(beta), now, close, now * sine(beta), np.exp(-abs(wrap(beta)) / 25)
            ],
        )
        return ans

    a0 = np.c_[c["pulse"], ctx * c["pulse"][:, None]]
    base = np.c_[shared, a0]
    common = np.c_[
        pool(np.exp(-a / 15)),
        pool((a >= 4) & (a <= 8)),
        pool((gap >= 4) & (gap <= 8)),
        pool((gap >= 9) & (gap <= 15)),
        pool(a <= 3),
        pool((a > 8) & (a <= 15)),
        pool(gap <= 15),
    ]
    model = partial_ridge(t, c, base, truth)
    sets = {k: {} for k in t["folds"]}

    def fit(name, z):
        for split, (p, _) in model(z, None).items():
            p = p.clip(0.0001, 0.9999)
            p[:, -3:] /= p[:, -3:].sum(1, keepdims=True)
            sets[split][name] = p

    fit("pulse", np.empty((n, 0)))
    fit("age", common)
    reports = c["sound"][i, s, 1:25].sum(1)
    recent = np.c_[
        pool(np.exp(-a / 15)),
        pool((a >= 4) & (a <= 8)),
        pool(a <= 3),
        pool((a > 8) & (a <= 15)),
        pool(a >= 16),
        pool(gap < 99),
        pool(reports >= 2),
        pool(reports >= 3),
    ]
    fixed = np.c_[recent, pool((gap >= 4) & (gap <= 7)), pool((gap >= 8) & (gap <= 15))]
    fit("recent", recent)
    fit("gap", fixed)

    def extra(d, sign=1):
        m = np.c_[pool(d[:, 1]), pool(d[:, 7]), pool(d[:, 6])]
        if sign < 0:
            m[:, [1, 5, 8, 12, 15, 19]] *= np.random.default_rng(4711).choice([-1, 1], (n, 1))
        return m

    phase = extra(b)
    fit("beat", np.c_[common, phase])
    fit("rhythm", np.c_[fixed, phase])
    fit("mirror", np.c_[common, extra(b, -1)])
    fit("late", np.c_[common, extra(cand["late"])])
    fit("wrong", np.c_[common, extra(cand["swap"])])
    fit("peer", np.c_[common, phase[t["wrong"]]])
    hidden = np.exp(-c["range"] / 600)
    direct = np.c_[common, c["range"] <= 600, hidden, hidden[:, None] * ctx]
    fit("range", direct)
    fit("bound", np.c_[direct, phase])
    gear = np.c_[c["gear"], c["range"] <= 600, hidden, hidden[:, None] * ctx]
    fit("gear", gear)
    fit("armed", np.c_[gear, common])
    fit("rich", np.c_[gear, common, phase])
    # Learned attribution transfer. Only observed training labels
    # enter the design matrix in the normal equations.
    burst = np.c_[
        np.ones(len(i)),
        a / 24,
        a <= 4,
        a <= 8,
        gap <= 7,
        gap <= 15,
        b[:, 1],
        b[:, 6],
        close,
        now,
        sine(beta),
        cosine(beta),
        sine(beta) * now,
        sine(beta) * b[:, 1],
        cosine(beta) * b[:, 1],
        np.exp(-abs(wrap(beta)) / 25),
    ]

    def vector(mass):
        values = np.zeros((n, burst.shape[1]))
        np.add.at(values, i, mass[:, None] * burst)
        return values

    teacher = vector(c["source"][i] == s)
    u = np.c_[base, common, teacher]
    demo = t["group"][c["g"]]
    ids = np.flatnonzero(c["ok"])
    ids = ids[np.argsort(demo[ids], kind="stable")]
    rows = np.split(ids, np.searchsorted(demo[ids], np.arange(1, demo.max() + 1)))
    xx = np.stack([u[j].T @ u[j] for j in rows])
    xy = np.stack([u[j].T @ truth[j] for j in rows])
    regular = np.eye(u.shape[1]) * 80
    regular[0, 0] = 0
    for split, folds in t["folds"].items():
        xh = {"teacher": teacher}
        for name, key in [("infer", "age"), ("chain", "beat"), ("inline", "live"), ("fresh", "update")]:
            xh[name] = vector(dist[split][key][i, s])
        for name in xh:
            sets[split][name] = np.zeros_like(truth)
        for train, test in folds:
            coef = np.linalg.solve(xx[train].sum(0) + regular, xy[train].sum(0))
            slots = np.flatnonzero(test[demo])
            lo = -teacher.shape[1]
            base_prediction = u[slots, :lo] @ coef[:lo]
            for name, block in xh.items():
                p = (base_prediction + block[slots] @ coef[lo:]).clip(0.0001, 0.9999)
                p[:, -3:] /= p[:, -3:].sum(1, keepdims=True)
                sets[split][name][slots] = p
    return sets


def evaluate(t, c, cand, dist, bank, y, keys):
    g = c["g"]
    ok = c["ok"]
    sector = c["source"]
    reports = ok & (c["count"] > 0)
    chosen = np.eye(13)[sector]
    multi = c["count"] > 1
    subsets = dict(
        all=reports,
        multiple=reports & multi,
        busy=reports & c["busy"],
        due=reports & c["due"],
        conflict=reports & c["conflict"],
        silent=reports & ~c["live"].any(1),
        fast=reports & c["brief"],
        distant=reports & (c["range"] > 600),
    )
    rows = []

    def compare(test, split, model, ref, subset, mask, p, q, truth):
        idx = np.flatnonzero(mask)
        if len(idx) < 20:
            return
        p, q, truth = p[idx], q[idx], truth[idx]
        err = ((p - truth) ** 2).sum(1)
        prev = ((q - truth) ** 2).sum(1)
        best = p[:, :12].argmax(1)
        score = p[np.arange(len(best)), best]
        target = truth[np.arange(len(best)), best]
        bin_id = np.minimum(9, (10 * score).astype(int))
        ece = np.abs(np.bincount(bin_id, weights=target - score)).sum() / len(idx)
        rows.append(
            dict(
                test=test,
                split=split,
                model=model,
                ref=ref,
                subset=subset,
                n=len(idx),
                wounds=len(np.unique(g[idx])),
                events=int(target.sum()),
                rate=target.mean(),
                expected=score.mean(),
                ece=ece,
                err=err.mean(),
                prev=prev.mean(),
                gain=(prev - err).mean(),
                **stats(c["f"].iloc[idx], prev - err),
            )
        )

    for split, models in dist.items():
        pairs = [
            ("beat", "age"),
            ("beat", "wrong"),
            ("beat", "early"),
            ("beat", "late"),
            ("beat", "drift"),
            ("bound", "range"),
            ("update", "live"),
            ("live", "age"),
            ("update", "beat"),
        ]
        for a, b in pairs:
            if a not in models or b not in models:
                continue
            p, q = models[a], models[b]
            for subset, m in subsets.items():
                if subset != "all" and (a, b) not in [("beat", "age"), ("update", "live")]:
                    continue
                compare("source", split, a, b, subset, m, p, q, chosen)
            compare("present", split, a, b, "all", reports, 1 - p[:, 12:], 1 - q[:, 12:], 1 - chosen[:, 12:])

            def normalize(x):
                z = x[:, :12]
                return z / z.sum(1, keepdims=True).clip(min=1e-10)

            compare(
                "choice",
                split,
                a,
                b,
                "multiple",
                reports & multi & (sector < 12),
                normalize(p),
                normalize(q),
                chosen[:, :12],
            )
    for split, models in bank.items():
        pairs = [
            ("beat", "age"),
            ("beat", "peer"),
            ("beat", "late"),
            ("beat", "mirror"),
            ("beat", "wrong"),
            ("age", "pulse"),
            ("bound", "range"),
            ("armed", "gear"),
            ("rich", "armed"),
            ("teacher", "age"),
            ("infer", "age"),
            ("chain", "infer"),
            ("gap", "recent"),
            ("rhythm", "gap"),
            ("fresh", "inline"),
            ("fresh", "age"),
            ("fresh", "beat"),
        ]
        for a, b in pairs:
            p, q = models[a], models[b]
            for j, key in enumerate(keys[:-3] + ["sign"]):
                if split != "strict" and key not in ("sign", "hit", "trade", "win", "refire", "rehit", "useful"):
                    continue
                portion = slice(j, j + 1) if key != "sign" else slice(-3, None)
                compare(key, split, a, b, "all", ok, p[:, portion], q[:, portion], y[:, portion])
                if (
                    split == "strict"
                    and (a, b) in [("beat", "age"), ("fresh", "age")]
                    and key in ("sign", "hit", "refire", "trade", "face", "win")
                ):
                    for sub in ["busy", "due", "fast", "silent"]:
                        compare(key, split, a, b, sub, subsets[sub], p[:, portion], q[:, portion], y[:, portion])
    clock = dict(r=t["r"][g], tick=t["tick"][g])
    for endpoint, level, when in [
        ("refire", 0.8, "refire_at"),
        ("rehit", 0.7, "rehit_at"),
        ("hit", 0.3, "hit"),
        ("useful", 0.15, "shot"),
        ("trade", 0.1, "killed"),
    ]:
        j = keys.index(endpoint)
        for model in ["pulse", "age", "beat", "chain", "fresh"]:
            p = bank["strict"][model][:, j]
            loc = alerts(clock, 0, ok & (p >= level), p)
            if not len(loc):
                continue
            good = loc[y[loc, j] > 0]
            rows.append(
                dict(
                    test="calls_" + endpoint,
                    split="strict",
                    model=model,
                    subset="all",
                    n=len(loc),
                    events=len(good),
                    rate=len(good) / len(loc),
                    expected=p[loc].mean(),
                    threshold=level,
                    lead=np.median(c[when][good]) / 64 if len(good) else np.nan,
                    second=((c["shot"][good] >= 64) & (c["shot"][good] <= 128)).sum()
                    if endpoint in ("hit", "trade", "useful")
                    else np.nan,
                    **stats(c["f"].iloc[loc], y[loc, j]),
                )
            )
    return pd.DataFrame(rows)


def examples(t, c, cand, dist, bank, keys):
    g = c["g"]
    sec = c["source"]
    idx = np.arange(len(g))
    p = dist["strict"]["beat"]
    q = dist["strict"]["age"]
    pick = p[:, :12].argmax(1)
    other = q[:, :12].argmax(1)
    score = p[idx, pick]
    diff = score - q[idx, pick]
    ok = c["ok"] & (c["count"] > 0)
    for tag, cond in [
        ("identified", c["conflict"] & (pick != other) & (pick == sec)),
        ("late", c["y"]["hit"] & (c["shot"] >= 64) & (pick == sec)),
        ("miss", c["conflict"] & (pick != sec)),
        ("trade", c["y"]["trade"] & (pick == sec)),
    ]:
        j = np.flatnonzero(ok & cond)
        if not len(j):
            continue
        k = j[np.argmax(diff[j])]
        block = c["f"].iloc[k]
        r = g[k]
        history = {int(d): np.flatnonzero(c["sound"][k, d]).tolist() for d in np.flatnonzero(c["has"][k])}
        print(
            "EX",
            tag,
            block.demo,
            block["round"],
            t["r"][r],
            t["tick"][r],
            slot(c["j"][k]),
            slot(t["k"][r]),
            slot(t["v"][r]),
            "history",
            history,
            "true",
            sec[k],
            "beat, age",
            pick[k],
            other[k],
            score[k].round(4),
            q[k, pick[k]].round(4),
            "shot hit death trade lost refire",
            *[int(c[v][k]) for v in ["shot", "hit", "victim_fell", "killed", "lost", "refire_at"]],
            "refire p",
            *[round(bank["strict"][m][k, keys.index("refire")], 3) for m in ["pulse", "age", "beat", "fresh"]],
            flush=True,
        )


def tempo(c, cand, names):
    i, s = cand["i"], cand["s"]
    g = cand["gap"]
    sub = (c["count"][i] == 1) & (g >= 4) & (g <= 15)
    fast = g[sub] <= 7
    a = cand["a"][sub]
    i, s = i[sub], s[sub]
    clock = np.digitize(a, [4, 8, 12, 17])
    count = c["sound"][i, s, 1:25].sum(1).clip(max=3)
    facing = np.digitize(abs(wrap(s * 30)), [31, 91])
    range_bin = np.digitize(c["range"][i], [600, 1200])
    same = c["live"][i, s]
    gear = c["gear"][i, 12] * 4000
    common = np.c_[clock, count, facing, range_bin, same]
    frame = c["f"].iloc[i]
    series = pd.factorize(frame.series)[0]
    n = series.max() + 1
    seed = np.random.default_rng(1028)
    draws = np.vstack([np.ones(n), seed.multinomial(n, np.full(n, 1 / n), size=1500)])
    side = np.where(s % 6 == 0, 0, np.where(s < 6, 1, -1))
    tasks = {k: names[k][i] for k in ["refire", "rehit", "hit", "useful", "trade", "turn", "win"]}
    tasks["net_sign"] = np.sign(c["turn"][i]) * side
    rows = []
    for name, cols in [("tempo", common), ("funding", np.c_[common, gear >= 2500])]:
        codes = pd.factorize(pd.MultiIndex.from_arrays(cols.T))[0]
        m = codes.max() + 1

        def cells(values, m=m, codes=codes):
            tab = np.zeros((n, m))
            np.add.at(tab, (series, codes), values)
            return draws @ tab

        left, right = cells(fast), cells(~fast)
        total = (left + right).clip(min=1)
        size = (left * right / total).sum(1)
        used = (left[0] * right[0] > 0)[codes]
        for test, target in tasks.items():
            one = (cells(target * fast) * right / total).sum(1) / size
            two = (cells(target * ~fast) * left / total).sum(1) / size
            low, high = np.quantile(one - two, [0.025, 0.975])
            rows.append(
                dict(
                    test=test,
                    subset=name,
                    model="fast",
                    ref="slow",
                    split="descriptive",
                    n=used.sum(),
                    fast=(used & fast).sum(),
                    slow=(used & ~fast).sum(),
                    rate=one[0],
                    prior=two[0],
                    contrast=one[0] - two[0],
                    series_low=low,
                    series_high=high,
                )
            )
    return pd.DataFrame(rows)


def main():
    t, c = load()
    raw = extract(t, c)
    names = outcomes(t, c, raw)
    cand = candidates(t, c)
    dist = source(t, c, cand)
    y = np.column_stack(list(names.values())).astype(float)
    bank = behaviors(t, c, cand, y, dist)
    table = evaluate(t, c, cand, dist, bank, y, list(names))
    table = pd.concat([table, tempo(c, cand, names)], ignore_index=True)
    table.to_csv(OUT / "clinozoisitecue.csv", index=False, float_format="%.9f")
    frame = (
        (table.split == "strict")
        & (table.model == "beat")
        & (table.ref == "age")
        & table.subset.isin(["all", "multiple"])
    )
    print(
        table.loc[frame, ["test", "subset", "n", "err", "prev", "gain", "series_low", "series_high"]].to_string(
            index=False
        )
    )
    examples(t, c, cand, dist, bank, list(names))


if __name__ == "__main__":
    main()
