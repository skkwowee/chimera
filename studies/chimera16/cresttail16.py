"""Predict all additional losses by five seconds given each possible opener.

Keep the existing pressure probabilities of the first opposing gun kill
and no gun kill. Refit the entire continuation for all positive opening
links. Estimate casualties other than the first victim on both teams,
including rare earlier utility deaths. Do not assume that the extra
losses happen later. The no-gun continuation remains unchanged.

Each cell of the conditional 6 by 5 law has a learned baseline logit.
Two shared linear scores move mass toward losses on the respective
sides, with smaller effects on losses past the first one per side.
Eliminate impossible cells using the current live counts after removing
the hypothetical victim. Training uses observed first gun events, with
half weight per admissible ordering on simultaneous deaths. Inference
enumerates all candidate openers and integrates predicted intervals
and how long the initial engagement lasted. All times are from the
original preplant clock. Round end absorbs remaining time.

A long fight means at least 16 ticks between first opposing firearm
damage within this pair (after the original clock) and the gun kill.
Two missing damage records are treated as immediate. This label is
observed only during training and for diagnostics. Do not infer intent
or awareness from the exposure features. Series intervals hold fitted
models fixed. Development only.

Full uses the identity and alignment of surviving teammates and their
relationship to recent shot, step and potential sight cues. Wrong rotates
the additional exposures to different teammates. History refits using
half-second-old teammate aim in the new response terms only. Time omits
the duration branch. Flat omits interval and duration. Reverse reweights
intervals back to front and invert exchanges the two duration masses.
Product breaks side dependence given opener identity. Same opener rates
throughout. Pool averages the old and new forecasts and was added after
reviewing strict scores.
"""

import argparse

import numpy as np
import pandas as pd
from braidtail16 import read as tails
from cascadegrid16 import BACK, load
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from order16 import weights
from reticleevent16 import data
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from strandfit16 import SPLITS
from strandgrid16 import targets
from triggergrid16 import bins
from volleyfirst16 import folds
from volleygrid16 import read, sequences

A, B = np.indices((6, 5)).reshape(2, 30)
LEFT, RIGHT = np.indices((6, 6)).reshape(2, 36)
ROLES = np.c_[0.55 * (A > 0) + 0.45 * A, 0.55 * (B > 0) + 0.45 * B]
PRIOR = -1.65 * (A + B)
# Absolute T/CT losses after counting one opening victim.
LOCATION = np.stack([6 * A + B + 1, 6 * (B + 1) + A])


def path(split):
    return OUT / f"cresttail-{split}-local.npz"


def outcomes():
    t = read()
    z = data()
    r = t["r"]
    np.testing.assert_array_equal(r, z["r"])
    when = targets()[r]
    dead = (when > 0).reshape(-1, 2, 5).sum(2)
    idx, w, k, _ = sequences(t)
    m = k >= 0
    idx, w, k = idx[m], w[m], k[m]
    np.testing.assert_array_equal(t["lead"][idx], when[idx, J[k]])
    first = np.minimum(z["hurt"][idx, k], z["hurt"][idx, BACK[k]])
    lag = t["lead"][idx] - first
    assert (lag < 0).sum() == 2
    elapsed = lag >= 16
    side = I[k] // 5
    u, v = dead[idx, side], dead[idx, 1 - side] - 1
    assert (v >= 0).all()
    absolute = dead @ [6, 1]
    np.testing.assert_array_equal(LOCATION[side, 5 * u + v], absolute[idx])
    return dict(
        r=r,
        i=idx,
        w=w,
        k=k,
        cell=5 * u + v,
        age=bins(t)[idx],
        long=elapsed,
        actual=absolute,
        positive=t["k"] >= 0,
        tie=t["alt"],
    )


def features(r):
    group = load()
    np.testing.assert_array_equal(group["r"], r)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        v, s, c = f["valid"], f["state"], f["cue"]
    with np.load(OUT / "replypath-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        path = f["x"]
        wrong = f["wrong"]
    n = len(r)
    s = s.astype("f", copy=False)
    c = c.astype("f", copy=False)
    core = group["base"]
    count = core[:, :, 1:3].astype(int)
    count[:, :, 1] -= 1
    # Candidate duel and preceding readiness/activity of the two players.
    state = s[:, :, [0, 2, 3, 4, 7, 8, 9, 10, 13, 15, 16, 17, 18, 19, 22, 23, 24, 25]]
    history = c[:, :, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
    delay = np.concatenate([state, history, core[:, :, [0, 5, 7]]], axis=2)
    # Keep information elsewhere on the map the same for every control.
    world = np.concatenate(
        [group["pool"][:, :, [0, 1, 2, 3, 4, 5, 11]], group["pool"][:, BACK][:, :, [0, 1, 2, 3, 4, 5, 11]]], 2
    )
    # Helpers turning to the predicted shooter or leaving the line.
    # Snapshot before current aim is half a second earlier.
    helper = 5 * (J[:, None] // 5) + (J[:, None] + np.arange(1, 5)) % 5
    respond = 5 * helper + I[:, None] % 5

    def collect(links, prior=False):
        near = s[:, links, 0]
        aim = s[:, links, 2]
        was = s[:, links, 7]
        if prior:
            aim = was
        exposure = s[:, links, 9] * s[:, links, 16]
        recent = np.maximum(c[:, links, 4], c[:, links, 9])
        recoil = np.maximum(c[:, links, 1], c[:, links, 7])
        change = aim - was
        return np.stack(
            [
                (near * aim).max(2),
                (near * was).max(2),
                (near * change * recent).max(2),
                (near * change * recoil).max(2),
                (near * recent * aim).sum(2),
                (near * recoil * aim).sum(2),
                (exposure * aim).max(2),
                (near * aim).sum(2),
            ],
            2,
        )

    current = collect(respond)
    historical = collect(respond, True)
    with np.load(OUT / "reticleboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        perm = f["peer"]
        assert perm.shape == (n, 25)
    tick = np.arange(n)[:, None]
    p = np.where(I < 5, np.arange(50), BACK)
    col = perm[:, p]
    link = np.where(I < 5, col, BACK[col])
    assert v[tick, link][v].all()
    common = np.concatenate([core, state, history, world], axis=2)

    def combine(k, project, view):
        disjoint = group[k][:, :, [6, 7, 8, 9, 10, 11, 13]]
        return np.concatenate(
            [
                disjoint,
                disjoint[:, BACK],
                project[:, :, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 14, 15, 18, 19, 20]],
                view,
            ],
            axis=2,
        ).astype("f", copy=False)

    support = combine("duel", path, current)
    alt = combine("wrong", wrong, current[tick, link])
    common = common.astype("f", copy=False)
    return dict(valid=v, count=count, common=common, delay=delay, extra=support, swap=alt, history=historical)


def fit(x, y, count, w):
    # Regularized conditional exponential family. Number of features
    # does not grow with the number of bivariate response categories.
    valid = (count[:, 0, None] >= A) & (count[:, 1, None] >= B)
    row = np.arange(len(y))
    assert valid[row, y].all()
    mean = x.mean(0)
    scale = x.std(0).clip(0.30)
    z = np.ascontiguousarray((x - mean) / scale, dtype=float)
    target = ROLES[y]
    freq = np.bincount(y, weights=w, minlength=30)
    pre = np.linalg.inv(np.linalg.cholesky(0.16 * (z.T @ z) + 60 * np.eye(z.shape[1]))).T
    scale0 = (freq + 3) ** -0.5

    def objective(theta):
        beta = pre @ theta[30:].reshape(-1, 2)
        intercept = scale0 * theta[:30]
        logits = (z @ beta) @ ROLES.T + PRIOR + intercept
        logits[~valid] = -np.inf
        peak = logits.max(1)
        q = np.exp(logits - peak[:, None])
        total = q.sum(1)
        val = w @ (np.log(total) + peak - logits[row, y])
        q /= total[:, None]
        impact = q @ ROLES - target
        db = z.T @ (impact * w[:, None])
        di = w @ q - freq
        return val + 1.5 * (intercept @ intercept) + 30 * (beta * beta).sum(), np.r_[
            scale0 * (di + 3 * intercept), (pre.T @ (db + 60 * beta)).ravel()
        ]

    result = minimize(
        objective, np.zeros(30 + 2 * x.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=130, ftol=1.0e-8)
    )
    assert result.success, result.message
    beta = (pre @ result.x[30:].reshape(-1, 2)) / scale[:, None]
    return beta, -mean @ beta, scale0 * result.x[:30] + PRIOR


def dist(logit, offset, count):
    q = logit @ ROLES.T + offset
    q[(count[:, 0, None] < A) | (count[:, 1, None] < B)] = -np.inf
    return softmax(q, axis=1)


def interval(age):
    return np.eye(4)[age]


def clockfit(x, y, age, w):
    m = LogisticRegression(solver="newton-cholesky", C=0.12, max_iter=50, tol=1e-6)
    m.fit(np.c_[x, 2 * interval(age)], y, sample_weight=w)
    beta = m.coef_[0]
    return beta[:-4], m.intercept_[0] + 2 * beta[-4:]


def baseline(split, r):
    ref = tails(split)
    np.testing.assert_array_equal(ref["r"], r)
    with np.load(OUT / f"reticledir-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        first = f["support"]
    with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        weight = (f["time"] / f["timed"][:, None, :50].clip(min=1.0e-50)).transpose(0, 2, 1)
        start = f["pooled"][:, :50]
    np.testing.assert_allclose(weight.sum(2)[first[:, :50] > 0], 1, atol=1.0e-8)
    # Previous reply model conditional on the first named gun kill,
    # then old count residuals. Check this against its independent cache.
    from volleygrid16 import SECOND

    keep = ref["residual"]
    prev = np.empty((len(r), 50, 36), dtype="f")
    side = I // 5
    with np.load(OUT / f"replymix-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        both = f["two"].astype(float)
        single = f["single"]
    same = I[SECOND] // 5 == side[:, None]
    second = (both * same).sum(2)
    against = both.sum(2) - second
    del both
    for i in range(2):
        k = side == i
        chunk = single[:, k, None] * keep[:, 2 - i, None, :] + second[:, k, None] * keep[:, 5 - 2 * i, None, :]
        chunk += against[:, k, None] * keep[:, 4, None, :]
        prev[:, k] = chunk / start[:, k, None].clip(min=1.0e-50)
    np.testing.assert_allclose(prev.sum(2)[first[:, :50] > 0], 1, atol=1.0e-6)
    no = first[:, 50, None] * keep[:, 0]
    old = no + np.einsum("ij,ijk->ik", first[:, :50], prev)
    np.testing.assert_allclose(old.sum(1), 1, atol=1.0e-6)
    return first[:, :50], weight, no, old, prev


def fold_scores(t, z, use, groups):
    idx = t["i"]
    k = t["k"]
    age = t["age"]
    y = t["cell"]
    slot = np.cumsum(use) - 1
    n = use.sum()
    valid = z["valid"]
    rows = t["w"]
    start = z["count"][idx, k]
    observed = {name: z[name][idx, k].astype(float) for name in ("common", "extra", "swap", "delay")}
    methods = ["full", "wrong", "time", "flat", "history"]
    past = z["history"][idx, k].astype(float)
    coef = {
        v: dict(
            score=np.zeros((n, 50, 2)), age=np.zeros((n, 4, 2)), duration=np.zeros((n, 2)), offset=np.zeros((n, 30))
        )
        for v in methods
    }
    clock = np.zeros((n, 50, 4))
    seen = np.zeros(len(use), bool)
    for step, (a, b) in enumerate(groups):
        assert not (a & b).any() and not seen[b].any()
        seen[b] = True
        tr = a[idx]
        j = np.flatnonzero(b)
        u = slot[j]
        q, e = clockfit(observed["delay"][tr], t["long"][tr], age[tr], rows[tr])
        clock[u] = expit((z["delay"][b] @ q)[:, :, None] + e[None, None, :])
        for method in methods:
            f = "swap" if method == "wrong" else "extra"
            x = np.c_[observed["common"][tr], observed[f][tr]]
            if method == "history":
                x[:, -8:] = past[tr]
            if method != "flat":
                x = np.c_[x, interval(age[tr])]
            if method in ("full", "wrong", "history"):
                x = np.c_[x, t["long"][tr]]
            beta, bias, offset = fit(x, y[tr], start[tr], rows[tr])
            width = observed["common"].shape[1]
            stop = width + observed[f].shape[1]
            model = coef[method]
            model["score"][u] = z["common"][b] @ beta[:width] + z[f][b] @ beta[width:stop] + bias
            if method == "history":
                model["score"][u] += (z["history"][b] - z[f][b, :, -8:]) @ beta[stop - 8 : stop]
            model["offset"][u] = offset
            if method != "flat":
                model["age"][u] = beta[stop : stop + 4]
            if method in ("full", "wrong", "history"):
                model["duration"][u] = beta[-1]
        if step % 10 == 0:
            print("fold", step, flush=True)
    np.testing.assert_array_equal(seen, use)
    assert valid[idx, k].all()
    return coef, clock


def integrate(t, z, use, coef, clock, split):
    r = t["r"][use]
    first, time, no, old, prev = baseline(split, r)
    n = len(r)
    hit = use[t["i"]]
    idx = (np.cumsum(use) - 1)[t["i"][hit]]
    link = t["k"][hit]
    val = z["valid"][use]
    np.testing.assert_array_equal(first > 0, val)
    count = z["count"][use]
    pr = np.zeros((n, 50))
    methods = list(coef) + ["reverse", "invert", "product"]
    out = {k: no.copy() for k in methods}
    conditional = {k: np.zeros((len(idx), 36)) for k in methods}
    conditional["old"] = prev[idx, link].astype(float)
    del prev
    for start in range(0, n, 256):
        end = min(n, start + 256)
        a, b = np.where(val[start:end])
        loc = a + start
        lead = time[loc, b]
        sustain = clock[loc, b]
        pr[loc, b] = (lead * sustain).sum(1)
        counts = count[loc, b]

        event = (idx >= start) & (idx < end)
        ids = np.searchsorted(loc * 50 + b, idx[event] * 50 + link[event])
        np.testing.assert_array_equal(b[ids], link[event])

        def store(name, q, a=a, b=b, loc=loc, ids=ids, event=event, start=start, end=end):
            side = I[b] // 5
            # Aggregate all legal candidates. Identity is not observed
            # in the prospective result, only in conditional diagnostics.
            for arm in range(2):
                m = side == arm
                row = a[m]
                value = q[m] * first[loc[m], b[m], None]
                out[name][start:end, LOCATION[arm]] += np.add.reduceat(
                    value, np.r_[0, np.flatnonzero(np.diff(row)) + 1], axis=0
                )
                matched = I[link[event]] // 5 == arm
                chosen = np.flatnonzero(event)[matched]
                conditional[name][np.ix_(chosen, LOCATION[arm])] = q[ids[matched]]

        for method, p in coef.items():
            score = p["score"][loc, b]
            intercept = p["offset"][loc]
            if method == "flat":
                store(method, dist(score, intercept, counts))
                continue
            total = np.zeros_like(intercept)
            backward = np.zeros_like(intercept)
            invert = np.zeros_like(intercept)
            for age in range(4):
                x = score + p["age"][loc, age]
                lo = dist(x, intercept, counts)
                q = lo
                if method != "time":
                    hi = dist(x + p["duration"][loc], intercept, counts)
                    q = lo + (hi - lo) * sustain[:, age, None]
                    if method == "full":
                        backward += lead[:, 3 - age, None] * q
                        invert += lead[:, age, None] * (lo + hi - q)
                total += lead[:, age, None] * q
            store(method, total)
            if method == "full":
                both = total.reshape(-1, 6, 5)
                store("product", (both.sum(1, keepdims=True) * both.sum(2, keepdims=True)).reshape(-1, 30))
                store("reverse", backward)
                store("invert", invert)
        if start % 5120 == 0:
            print("propagate", start, flush=True)
    out["old"] = old
    for name, q in out.items():
        assert q.min() >= -1.0e-8
        np.testing.assert_allclose(q.sum(1), 1, atol=1.0e-6)
        np.testing.assert_allclose(conditional[name].sum(1), 1, atol=1.0e-6)
        np.testing.assert_allclose(q[:, 0], old[:, 0], atol=1.0e-9)
    partial = OUT / f"cresttail-{split}-working-local.npz"
    np.savez(partial, r=r, long=pr[idx, link], **out, **{"given_" + k: p for k, p in conditional.items()})
    partial.replace(path(split))


def build(split):
    d = development()[0]
    t = outcomes()
    use, groups = folds(d, t["r"], len(load_forecasts()[0]), split)
    z = features(t["r"])
    results, clock = fold_scores(t, z, use, groups)
    for k in ("common", "extra", "swap", "delay", "history"):
        del z[k]
    integrate(t, z, use, results, clock, split)


def value(split, d, t, r, x, live):
    from commitjoint16 import fitlog
    from strandcount16 import branch_fields

    if split == "strict":
        with np.load(OUT / "strandcount-local.npz") as f:
            np.testing.assert_array_equal(np.flatnonzero(f["pre"]), r)
            return f["grid"][r].reshape(-1, 36)
    use, groups = folds(d, t["r"], len(load_forecasts()[0]), split)
    np.testing.assert_array_equal(t["r"][use], r)
    y = d.win.to_numpy()[t["r"]]
    options = branch_fields(live[:, None], LEFT, RIGHT)
    train = np.c_[x, options[np.arange(len(y)), t["actual"]]]
    payoff = np.zeros((len(r), 36))
    for a, b in groups:
        model = fitlog(train[a], y[a])
        beta = model.coef_[0]
        cut = x.shape[1]
        base = x[b] @ beta[:cut] + model.intercept_[0]
        payoff[b[use]] = expit(base[:, None] + options[b] @ beta[cut:])
    return payoff


def losses(bank, y):
    result = {}
    net = np.eye(11)[5 + RIGHT - LEFT]
    count = LEFT + RIGHT
    for k, p in bank.items():
        diff = p - y
        result[k] = dict(
            count=(diff * diff).sum(1),
            balance=((diff @ net) ** 2).sum(1),
            two=(diff @ (count >= 2)) ** 2,
            three=(diff @ (count >= 3)) ** 2,
            both=(diff @ ((LEFT > 0) & (RIGHT > 0))) ** 2,
        )
    return result


def paired(split, scope, frame, out, wt):
    wt = wt / wt.sum()
    pairs = [(k, "full") for k in out if k != "full"]
    if "pool" in out:
        pairs.append(("old", "pool"))
    if "duration" in out:
        pairs = [("constant", "duration")]
    keys = [(a, b, q) for a, b in pairs for q in out[a]]
    old = np.stack([out[a][q] for a, b, q in keys], axis=1)
    new = np.stack([out[b][q] for a, b, q in keys], axis=1)
    gain = (old - new) * wt[:, None]
    fields = dict(base=wt @ old, brier=wt @ new, gain=gain.sum(0))
    for k in ("series", "event", "map"):
        code = pd.factorize(frame[k])[0]
        n = code.max() + 1
        mass = np.bincount(code, wt)
        effect = np.stack([np.bincount(code, a) for a in gain.T], 1)
        fields[k + "_n"] = np.full(len(keys), n)
        fields[k + "_up"] = (effect > 0).sum(0)
        fields[k + "_omit_min"] = ((effect.sum(0) - effect) / (1 - mass[:, None])).min(0)
        if k != "map":
            rng = np.random.default_rng(16)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=10000)
            avg = (draws @ effect) / (draws @ mass)[:, None]
            fields[k + "_low"], fields[k + "_high"] = np.quantile(avg, [0.025, 0.975], axis=0)
    if scope == "all":
        control = compare(frame, old[:, 0] - new[:, 0], wt)
        for k, v in control.items():
            np.testing.assert_allclose(fields[k][0], v, atol=1.0e-10)
    return [
        dict(split=split, scope=scope, ref=a, model=b, task=q, n=len(frame), **{k: v[j] for k, v in fields.items()})
        for j, (a, b, q) in enumerate(keys)
    ]


def evaluate(split, d, t, x, live, hidden):
    with np.load(path(split)) as f:
        r = f["r"]
        duration = f["long"]
        conditional = {k[6:]: f[k] for k in f if k.startswith("given_")}
        bank = {k: f[k] for k in f if k not in ("r", "long") and not k.startswith("given_")}
    bank["pool"] = (bank["old"] + bank["full"]) * 0.5
    conditional["pool"] = (conditional["old"] + conditional["full"]) * 0.5
    ix = np.searchsorted(t["r"], r)
    np.testing.assert_array_equal(t["r"][ix], r)
    if split == "strict":
        with np.load(OUT / "strandcount-local.npz") as f:
            for k in ("independent", "coupled"):
                bank[k] = f[k][r].reshape(-1, 36)
    with np.load(OUT / f"strandvalue-{split}-local.npz") as f:
        bank["previous"] = f["held"][r]
        reference = f["count"][r]
        direct = f["direct"][r]
    for p in bank.values():
        live0 = live[ix]
        assert p[(live0[:, 0, None] < LEFT) | (live0[:, 1, None] < RIGHT)].max(initial=0) < 1.0e-6
    y = np.eye(36)[t["actual"][ix]]
    frame = d.iloc[r]
    score = losses(bank, y)
    with np.load(OUT / f"braidrate-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(score["old"]["count"], f["pressure_counts"], atol=1.0e-6)
    surface = value(split, d, t, r, x, live)
    forecasts = {k: (p * surface).sum(1) for k, p in bank.items()}
    np.testing.assert_allclose(reference, forecasts["previous"], atol=1.0e-7)
    forecasts["direct"] = direct
    with np.load(OUT / f"apexpay-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        forecasts["pressure"] = f["pressure"]
    win = {k: dict(win=(v - frame.win.to_numpy()) ** 2) for k, v in forecasts.items()}
    rows = []
    for scope, mask in dict(all=r >= 0, unique=~t["tie"][ix], ray=~hidden[r], hidden=hidden[r]).items():
        fr = frame.iloc[mask]
        for result, w in ((score, np.ones(len(fr))), (win, weights(fr))):
            subset = {k: {q: z[mask] for q, z in values.items()} for k, values in result.items()}
            if scope != "all":
                subset = {
                    k: v for k, v in subset.items() if k in ("old", "full", "pool", "time", "flat", "wrong", "history")
                }
            rows += paired(split, scope, fr, subset, w)
    # Descriptive high-count warnings on all clocks and the same
    # pooled model's threshold crossings. Exploratory after first fit.
    high = (LEFT + RIGHT) >= 3
    actual = y @ high
    for k in ("full", "old", "pool", "time", "flat"):
        p = bank[k] @ high
        for name, source in (("own", p), ("same", bank["pool"] @ high)):
            for cut in (0, 0.05, 0.10, 0.2):
                keep = source >= cut
                if not keep.any() or (cut == 0 and name == "same"):
                    continue
                rows.append(
                    dict(
                        split=split,
                        scope="alert",
                        task="three",
                        ref=name,
                        model=k,
                        n=keep.sum(),
                        predicted=p[keep].mean(),
                        observed=actual[keep].mean(),
                        hits=actual[keep].sum(),
                        threshold=cut,
                        false_calls=keep.sum() - actual[keep].sum(),
                    )
                )
    # Diagnostic only: score the link indexed by the actual first gun
    # event. All timings are still latent in the model predictions.
    selected = np.isin(t["i"], ix)
    i = t["i"][selected]
    f = d.iloc[t["r"][i]]
    wt = t["w"][selected]
    known = np.eye(36)[t["actual"][i]]
    obs = t["long"][selected]
    detail = losses(conditional, known)
    rows += paired(split, "given", f, detail, wt)
    use, groups = folds(d, t["r"], len(load_forecasts()[0]), split)
    prior = np.empty(len(i))
    for a, b in groups:
        tr = a[t["i"]]
        prior[b[i]] = np.average(t["long"][tr], weights=t["w"][tr])
    rows += paired(
        split, "given", f, dict(duration=dict(long=(duration - obs) ** 2), constant=dict(long=(prior - obs) ** 2)), wt
    )
    if split == "strict":
        for j in range(4):
            for long in (False, True):
                m = (t["age"][selected] == j) & (obs == long)
                w = wt[m] / wt[m].sum()
                cell = t["cell"][selected][m]
                rows.append(
                    dict(
                        split=split,
                        scope="observed",
                        task="long" if long else "quick",
                        interval=j,
                        n=wt[m].sum(),
                        own_more=w @ (cell >= 5),
                        other_more=w @ (cell % 5 > 0),
                        any_more=w @ (cell > 0),
                    )
                )
    return rows


def score():
    from leanforce16 import models
    from strandgrid16 import grid

    d, h = development()[:2]
    t = outcomes()
    pre, raw, book, _ = models(d, h)
    r = t["r"]
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    live = (h[r, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    hidden = grid()["hidden"]
    df = pd.DataFrame([v for split in SPLITS for v in evaluate(split, d, t, x, live, hidden)])
    df.to_csv(OUT / "cresttail.csv", index=False, float_format="%.11f")
    print(
        df.query("split=='strict' and scope=='all' and task in ['count','win']")[
            ["task", "ref", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.split:
        build(args.split)
    else:
        if not args.score:
            for s in SPLITS:
                build(s)
        score()
