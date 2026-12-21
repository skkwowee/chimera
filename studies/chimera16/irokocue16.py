"""Iroko. A fixed smoke opening clock for short-horizon replay forecasts.

Development only. Fixed primary before scoring, following the exploratory
Balsa diagnostic on this same panel. Use the Teak preplant clocks, with
one vote per qualifying living cross-team pair at each pause. Exactly one
estimated smoke crosses either eye-to-torso line. At least one crossed
direction also has an unflashed potential wall and viewport sightline.
Short rounds without a hit are misses. These are spectator measurements.
No claim of actual perception, intent or a causal smoke effect is possible.

Primary endpoint is first positive opposing firearm HP damage on this
pair, either direction, ticks 1..64. Compare strict Brier of two pooled
logistic hazards. In each of twelve future 16-tick bins, Soft averages
clip(age + lead - 20, 0, 1) across the 16 ticks. Hard averages an indicator
that age + lead has reached 22.0625 seconds. Both numbers come from Balsa.
Age means elapsed seconds since detonation at the pause. Neither fit
reads a future expiration, realized through-smoke flag or later pose.
Other controls include Step at 20.5 seconds, Early and Late shifting Soft
five seconds, Wrong using the nearest other active smoke to midpoint or
zero, and None without the mask. Late has effectively zero support.
Interact adds alignment and alignment changes for ready players times
Soft. Build and Fade refit direct Teak regressions for this one-second
endpoint. Direct variants add a mean one-second mask to Build instead.

Training includes a row per bin still at risk of the pair's first damage.
The predictors use the pause or earlier, bin intercepts and interactions
decaying with a .65-second time constant. Standardize on training rows,
with an L2 penalty equivalent to C=.1 and unpenalized intercept. Forecast
all future bins unconditionally at the pause by propagating the no-hit
probability. Timing reports Brier averaged over twelve cumulative forecasts
and log loss of the thirteen categories including no hit. Half and Three
refer to 32 and 192 ticks, Late to 65..192 ticks.

Exploratory Clean and Preview require first hit ticks 64..192 or 33..128
strictly ahead of all other opposing gun damage. Move tick 64 into bin
five for these labels and masks. Fit two logits in each bin given no hit
for any pair in earlier bins. First model this pair winning the bin and
then a competing hit given this pair did not win it. The latter hazard
is held fixed across variants. Add current competing pressure to both.
No actual survival or competing event is used to issue a forecast.

Threshold selects the first eligible pause per round and the highest
pair there. 50% for One, 20% for Clean and Preview. Quiet requires no
discharge by either player in ticks -127..0. Quiet_dark further requires
both directions screened and no potential view in either direction in
the last five sampled poses. Turn means either alignment exp(-angle/20)
improves by over .2 versus the prior half-second pose. Shared uses the
first clock qualifying by either Hard or Soft. Unique means it qualifies
only under this model at that first clock. Useful and useful_quarter count
One hits before all other opposing damage with >=32 or >=16 ticks of lead.
Volume50 uses a retrospective paired volume, with a separate threshold
set by each model's 50th largest round maximum. Age-only selects the
oldest qualifying quiet smoke on the first 18..<20s opportunity.

Strict excludes event, map and both teams. Other development refits
overlap. Whole-series intervals hold forecasts fixed and omit model
selection and refit uncertainty. Positive gain reduces Brier. ECE has
ten equal-width bins. The local strict archive matches Teak pair rows.
"""

import numpy as np
import pandas as pd
from balsacue16 import pressure
from history16 import OUT
from islegrid16 import SPLITS
from scipy.special import expit
from teakcue16 import design, predict, read, select, stats

BINS = np.arange(12)
TIMES = (np.arange(1, 193) / 64).reshape(12, 16)


def masks(z, competing=False):
    """Fixed time shifts. Only smoke age at the cutoff is available."""
    age = z["age"][:, None, None]

    def means(x):
        bins = x.mean(2)
        if competing:
            bins[:, 3] = x[:, 3, :15].mean(1)
            bins[:, 4] = (bins[:, 4] * 16 + x[:, 3, -1]) / 17
        return bins

    def soft(t):
        return means(np.clip(t - 20, 0, 1))

    def hard(t):
        return means(age + TIMES >= t)

    return dict(
        hard=hard(22.0625),
        soft=soft(age + TIMES),
        step=hard(20.5),
        early=soft(age + TIMES + 5),
        late=soft(age + TIMES - 5),
        wrong=soft(z["wrong_age"][:, None, None] + TIMES),
    )


def context(z):
    """Geometry, previous aim and current impairment, all fixed at clock."""
    x = z["x"]
    age = z["age"]
    n = len(age)
    pair = np.c_[z["i"], z["j"]]
    with np.load(OUT / "pastview-local.npz") as f:
        flash = f["flash"][z["r"][:, None], -1, pair]
    assert np.allclose(flash > 0, x[:, 24:26].astype(bool))
    aim = x[:, 2:4]
    before = x[:, 7:9]
    ready = x[:, 16:18]
    exposure = z["clear"].sum(1)
    fire = x[:, 26:28]
    recent = x[:, 28:30]
    delta = aim - before
    fired = fire.max(1)
    assert np.array_equal(fired, z["fired"])
    # Teak rich columns 0:26 state, 26:36 cues, 38:40 living side
    # counts, 40 active smokes, 42:44 radial gaps, 50:52 approach.
    static = np.c_[
        x[:, 0],
        aim.max(1),
        aim.min(1),
        delta.max(1),
        delta.min(1),
        ready.mean(1),
        x[:, 22:24].mean(1),
        flash.max(1).clip(0, 3),
        exposure,
        x[:, 18:20].min(1),
        x[:, 38:40].sum(1),
        x[:, 40],
        x[:, 42:44].min(1),
        x[:, 50:52].mean(1),
        fire.sum(1),
        recent.max(1),
        x[:, 30:32].max(1),
        x[:, 32:34].max(1),
        x[:, 34:36].max(1),
        age < 1,
    ]
    middle = TIMES.mean(1)
    decay = np.exp(-middle / 0.65)
    fast = np.c_[x[:, 0], aim.max(1), delta.max(1), x[:, 22:24].mean(1), fired, age < 1]
    baseline = np.concatenate(
        [
            np.broadcast_to(static[:, None, :], (n, 12, static.shape[1])),
            np.broadcast_to(np.eye(12)[None, :, 1:], (n, 12, 11)),
            fast[:, None, :] * decay[None, :, None],
        ],
        axis=2,
    )
    assert np.isfinite(baseline).all()
    return baseline


def logistic(x, y, start=None, penalty=10.0):
    """Standardized pooled logistic fit by Newton steps with backtracking."""
    y = y.astype(float)
    p = x.shape[1]
    coef = np.zeros(p)
    if start is None:
        coef[0] = np.log(y.mean() / (1 - y.mean()))
    else:
        coef[: len(start)] = start
    reg = np.full(p, penalty)
    reg[0] = 0

    def value(b):
        z = x @ b
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * (reg * b) @ b

    for _ in range(30):
        fit = expit(x @ coef)
        grad = x.T @ (fit - y) + reg * coef
        if abs(grad).max() < 1e-5:
            return coef
        h = x.T @ ((fit * (1 - fit))[:, None] * x) + np.diag(reg)
        step = np.linalg.solve(h, grad)
        delta = step @ grad
        before = value(coef)
        scale = 1
        while value(coef - scale * step) > before - 1e-4 * scale * delta + 1e-10:
            scale *= 0.5
            assert scale > 1e-7
        coef -= scale * step
    raise ValueError("Nonconvergent logistic")


def split(z, s, baseline, features, events=None):
    k = z["k"]
    lead = z["tick"]
    frame = z["frame"]
    tr, te = z["flags"][s]
    test = te[:, k].any(0)
    assert (te[:, k].sum(0) <= 1).all()
    risk = lead[:, None] > BINS * 16
    first = risk & (lead[:, None] <= (BINS + 1) * 16)
    np.testing.assert_array_equal(first.sum(1), lead <= 192)
    if events is not None:
        risk, first = events
        assert not (first & ~risk).any()
    bank = {name: np.full(risk.shape, np.nan) for name in ("none", *features)}
    reference = s == "strict" and events is None
    for a, b in zip(tr, te, strict=True):
        fit = a[k]
        check = b[k]
        if not check.any():
            continue
        assert not np.intersect1d(frame.series[fit], frame.series[check]).size
        if s == "strict":
            for key in ("event", "map"):
                assert not np.intersect1d(frame[key][fit], frame[key][check]).size

            def teams(sub):
                return set("|".join(sub).split("|"))

            assert not teams(frame.pair[fit].unique()) & teams(frame.pair[check].unique())
        selected = fit[:, None] & risk
        y = first[selected]
        x = baseline[selected]
        out = baseline[check].reshape(-1, x.shape[1])

        def standardize(x, out):
            mu = x.mean(0)
            sd = x.std(0)
            sd = np.where(sd < 1e-7, 1, sd)
            return (x - mu) / sd, (out - mu) / sd

        x, out = standardize(x, out)
        x = np.c_[np.ones(len(x)), x]
        out = np.c_[np.ones(len(out)), out]
        base = logistic(x, y)
        bank["none"][check] = expit(out @ base).reshape(-1, 12)
        for model, f in features.items():
            extra, held = standardize(f[selected].reshape(y.size, -1), f[check].reshape(len(out), -1))
            vec = logistic(np.c_[x, extra], y, base)
            score = expit(out @ vec[: len(base)] + held @ vec[len(base) :])
            if reference and model == "soft":
                # Check one full training design against the independent
                # solver used for Teak's direct models.
                from sklearn.linear_model import LogisticRegression

                ref = LogisticRegression(C=0.1, tol=1e-10, max_iter=600)
                ref.fit(np.c_[x[:, 1:], extra], y)
                calc = ref.predict_proba(np.c_[out[:, 1:], held])[:, 1]
                np.testing.assert_allclose(calc, score, rtol=0, atol=1e-5)
                reference = False
            bank[model][check] = score.reshape(-1, 12)
    for values in bank.values():
        np.testing.assert_array_equal(np.isfinite(values).all(1), test)
    return test, bank


def masses(hazard):
    free = np.cumprod(1 - hazard, axis=1)
    m = np.c_[np.ones(len(free)), free[:, :-1]] * hazard
    return m


def competing(z, t, s, baseline, pressure_):
    """Two competing risks per bin. Between-pair ties count for the rival."""
    edges = (BINS + 1) * 16
    edges[3] = 63
    lo = np.r_[0, edges[:-1]]
    event = np.minimum(t["lead"], t["other_hit"])
    risk = event[:, None] > lo
    happened = risk & (event[:, None] <= edges)
    pair = happened & (t["lead"] < t["other_hit"])[:, None]
    rival = happened & ~pair
    np.testing.assert_array_equal(
        pair[:, 4:].any(1), (t["lead"] >= 64) & (t["lead"] <= 192) & (t["lead"] < t["other_hit"])
    )
    more = np.broadcast_to(pressure_[:, None, :], (*risk.shape, pressure_.shape[1]))
    base = np.concatenate([baseline, more], axis=2)
    ft = masks(z, True)
    del ft["late"]
    test, ph = split(z, s, base, ft, (risk, pair))
    # Other damage wins this interval conditional on the pair not winning it.
    # Use the same rival law across all smoke controls and mask variants.
    check, oh = split(z, s, base, {}, (risk & ~pair, rival))
    np.testing.assert_array_equal(test, check)
    out = {}
    preview = {}
    for name, p in ph.items():
        other = (1 - p) * oh["none"]
        stay = 1 - p - other
        assert stay[test].min() > -1e-8
        free = np.c_[np.ones(len(p)), np.cumprod(stay, axis=1)]
        pred = free[:, :-1] * p
        total = pred.sum(1) + (free[:, :-1] * other).sum(1) + free[:, -1]
        np.testing.assert_allclose(total[test], 1, atol=1e-8)
        out[name] = pred[:, 4:].sum(1)
        preview[name] = pred[:, 2:8].sum(1)
    return out, preview


def direct(z, s, features):
    raw = design(z)
    one = {key: raw[key] for key in ("build", "fade")}
    for name in ("soft", "hard", "step"):
        one["direct_" + name] = np.c_[raw["build"], features[name][:, :4].mean(1)]
    _, bank, _ = predict(z, s, one, z["tick"] <= 64)
    return bank


def forecasts(z, t, s, baseline, features, pressure_):
    test, haz = split(z, s, baseline, features)
    mass = {name: masses(v) for name, v in haz.items()}
    one = {key: v[:, :4].sum(1) for key, v in mass.items()}
    one.update(direct(z, s, features))
    half = {key: v[:, :2].sum(1) for key, v in mass.items()}
    three = {key: v.sum(1) for key, v in mass.items()}
    # First pair hit in ticks 65..192, irrespective of the rest of the map.
    late = {key: v[:, 4:].sum(1) for key, v in mass.items()}
    clean, preview = competing(z, t, s, baseline, pressure_)
    return test, dict(one=one, half=half, three=three, late=late, clean=clean, preview=preview), mass


def prep():
    z = read()
    with np.load(OUT / "teakcue-local.npz") as f:
        t = {k: f[k] for k in ("lead", "tick", "other_hit", "r", "i", "j")}
    for k in ("r", "i", "j"):
        np.testing.assert_array_equal(t[k], z[k])
    np.testing.assert_array_equal(t["lead"], np.where(z["tick"] <= 192, z["tick"], 999))
    x = context(z)
    f = masks(z)
    raw = z["x"]
    ready = raw[:, 16:18]
    aimed = raw[:, 2:4]
    change = aimed - raw[:, 7:9]
    waiting = (aimed * ready).max(1)
    turned = (change * ready).max(1)
    f["interact"] = f["soft"][:, :, None] * np.c_[np.ones(len(raw)), waiting, turned][:, None]
    return z, t, x, f, pressure(z)


def labels(t):
    lead = t["lead"]
    return dict(
        one=lead <= 64,
        half=lead <= 32,
        three=lead <= 192,
        late=(lead > 64) & (lead <= 192),
        preview=(lead > 32) & (lead <= 128) & (lead < t["other_hit"]),
        clean=(lead >= 64) & (lead <= 192) & (lead < t["other_hit"]),
    )


def gain(frame, mask, values):
    return stats(frame.iloc[mask], np.asarray(values)[mask])


def calibration(p, y):
    group = (10 * p).astype(int).clip(0, 9)
    return abs(np.bincount(group, p - y)).sum() / len(p)


def compare(z, t, s, test, bank, rows):
    frame = z["frame"]
    f = labels(t)
    age = z["age"]
    quiet = ~z["fired"]
    x = z["x"]

    def score(task, scope, mask, pairs):
        trial = mask & test
        if trial.sum() < 2:
            return
        y = f[task][trial]
        d = frame.iloc[trial]
        for ref, model in pairs:
            old = bank[task][ref]
            new = bank[task][model]
            p0 = old[trial]
            p = new[trial]

            def nll(v):
                return -np.log(np.where(y, v, 1 - v).clip(1e-12)).mean()

            a = (p0 - y) ** 2
            b = (p - y) ** 2
            rows.append(
                dict(
                    task=task,
                    split=s,
                    scope=scope,
                    ref=ref,
                    model=model,
                    n=len(y),
                    hits=y.sum(),
                    series=d.series.nunique(),
                    rounds=len(d.drop_duplicates(["series", "demo", "round"])),
                    forecast=p.mean(),
                    ref_forecast=p0.mean(),
                    rate=y.mean(),
                    base=a.mean(),
                    score=b.mean(),
                    gain=(a - b).mean(),
                    ref_nll=nll(p0),
                    nll=nll(p),
                    ref_ece=calibration(p0, y),
                    ece=calibration(p, y),
                    **stats(d, a - b),
                )
            )

    main = [("hard", "soft")]
    for task in bank:
        comparisons = main + [(key, "soft") for key in ("none", "step", "early", "wrong")]
        if task == "one":
            comparisons.extend(
                [
                    ("late", "soft"),
                    ("soft", "interact"),
                    ("build", "soft"),
                    ("fade", "soft"),
                    ("build", "direct_soft"),
                    ("fade", "direct_soft"),
                    ("direct_hard", "direct_soft"),
                    ("direct_step", "direct_soft"),
                    ("soft", "direct_soft"),
                ]
            )
        score(task, "all", test, comparisons)
    first = select(z, np.ones(len(age)), test)
    turn = (x[:, 2:4] - x[:, 7:9]).max(1) > 0.2
    special = dict(
        first=first,
        alt=z["alt"],
        quiet=quiet,
        firing=~quiet,
        blind=x[:, 24:26].max(1) > 0,
        clear_eyes=x[:, 24:26].max(1) == 0,
        turn=turn,
        steady=~turn,
        quiet_dark=quiet & z["double"] & z["no_look"],
        below19=age < 19,
        from19=age >= 19,
        from19_quiet=(age >= 19) & quiet,
        age19=(age >= 19) & (age < 20),
        age20=(age >= 20) & (age < 21),
        age21=age >= 21,
    )
    for key, mask in special.items():
        if key in ("first", "quiet", "from19") or s == "strict":
            score("one", key, mask, main + ([("wrong", "soft")] if key == "alt" else []))
    if s == "strict":
        for name in frame["map"].unique():
            score("one", "omit_" + name, ~frame["map"].eq(name).to_numpy(), main)
        for j in range(5):
            p = bank["one"]["soft"]
            score("one", "bin" + str(j), (p * 5).astype(int).clip(0, 4) == j, main)


def timing(z, t, s, test, masses_, rows):
    frame = z["frame"]
    stop = t["lead"]
    col = np.minimum((stop - 1) // 16, 12)
    event = stop[:, None] <= 16 * (BINS + 1)

    def score(m):
        full = np.c_[m, 1 - m.sum(1)]
        assert (full[test] >= -1e-9).all()
        prob = full[np.arange(len(col)), col]
        return ((m.cumsum(1) - event) ** 2).mean(1), -np.log(prob.clip(1e-12))

    new, nll = score(masses_["soft"])
    for ref in ("hard", "step", "wrong", "early", "none"):
        base, before = score(masses_[ref])
        rows.append(
            dict(
                task="timing",
                split=s,
                scope="all",
                ref=ref,
                model="soft",
                n=test.sum(),
                series=frame.series[test].nunique(),
                base=base[test].mean(),
                score=new[test].mean(),
                gain=(base - new)[test].mean(),
                ref_nll=before[test].mean(),
                nll=nll[test].mean(),
                **gain(frame, test, base - new),
            )
        )


def alerts(z, t, s, test, bank, rows):
    frame = z["frame"]
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    quiet = ~z["fired"]
    y = labels(t)

    def emit(task, scope, model, v, threshold, selected):
        assert not (selected & ~test).any()
        n = selected.sum()
        if not n:
            return
        assert len(np.unique(group[selected])) == n
        hit = y[task][selected]
        lead = t["lead"][selected]
        first = lead < t["other_hit"][selected]
        no_pair = lead > 192
        if task == "one":
            other = hit & ~first
            slower = (lead > 64) & ~no_pair
            counts = dict(
                slower=slower.sum(),
                preempted_hits=other.sum(),
                useful=((lead >= 32) & hit & first).sum(),
                useful_quarter=((lead >= 16) & hit & first).sum(),
            )
            assert hit.sum() + slower.sum() + no_pair.sum() == n
        else:
            a, b = (64, 192) if task == "clean" else (33, 128)
            stolen = (lead >= a) & (lead <= b) & ~first
            slower = (lead > b) & ~no_pair
            sooner = lead < a
            counts = dict(sooner=sooner.sum(), slower=slower.sum(), preempted_miss=stolen.sum())
            assert hit.sum() + sooner.sum() + stolen.sum() + slower.sum() + no_pair.sum() == n
        d = frame.iloc[selected]
        ci = stats(d, hit.astype(float))
        rows.append(
            dict(
                task="alert_" + task,
                split=s,
                scope=scope,
                model=model,
                n=n,
                rounds=len(np.unique(group[test])),
                series=d.series.nunique(),
                hits=hit.sum(),
                rate=hit.mean(),
                forecast=v[selected].mean() if v is not None else np.nan,
                rate_low=ci.get("series_low"),
                rate_high=ci.get("series_high"),
                median_lead=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                no_pair=no_pair.sum(),
                threshold=threshold,
                **counts,
            )
        )

    for task, cut in (("one", 0.5), ("clean", 0.2), ("preview", 0.2)):
        names = ["soft", "hard", "step", "early", "wrong", "none"]
        if task == "one":
            names += ["direct_soft", "fade"]
        for name in names:
            v = bank[task][name]
            emit(task, "threshold", name, v, cut, select(z, v, test, cut))
            if s == "strict" or task == "preview":
                emit(task, "quiet", name, v, cut, select(z, v, test & quiet, cut))
            if s == "strict":
                peak = np.full(group.max() + 1, -1.0)
                np.maximum.at(peak, group[test], v[test])
                threshold = np.sort(peak)[-50]
                chosen = select(z, v, test, threshold)
                assert chosen.sum() == 50
                emit(task, "volume50", name, v, threshold, chosen)
    emit("preview", "quiet_age18_20", "age", None, np.nan, select(z, z["age"], quiet & test & (z["age"] < 20), 18))
    # A common clock isolates the order of pairs from a different alert time.
    clock = np.maximum(bank["one"]["hard"], bank["one"]["soft"])
    active = select(z, clock, test, 0.5)
    shared = test & np.isin(z["k"], z["k"][active])
    for name in ("soft", "hard"):
        v = bank["one"][name]
        choices = select(z, v, shared, 0.0)
        assert choices.sum() == active.sum()
        emit("one", "shared", name, v, 0.5, choices)
        alternative = bank["one"]["soft" if name == "hard" else "hard"]
        reaches = np.unique(z["k"][shared & (alternative >= 0.5)])
        unique = choices & ~np.isin(z["k"], reaches)
        assert (v[unique] >= 0.5).all()
        emit("one", "unique", name, v, 0.5, unique)


def archive(z, t, bank, mass):
    fields = {key: t[key] for key in ("r", "i", "j", "tick")}
    for key in ("soft", "hard", "step"):
        fields["mass_" + key] = mass[key]
    for task in ("one", "clean", "preview"):
        for key, p in bank[task].items():
            fields[task + "_" + key] = p
            if key in ("soft", "hard", "direct_soft"):
                fields["alert_" + task + "_" + key] = select(z, p, np.isfinite(p), 0.5 if task == "one" else 0.2)
                if task == "preview":
                    fields["quiet_" + task + "_" + key] = select(z, p, ~z["fired"], 0.2)
    np.savez(OUT / "irokocue-local.npz", **fields)


def main():
    z, t, x, f, q = prep()
    rows = []
    for s in SPLITS:
        test, p, m = forecasts(z, t, s, x, f, q)
        compare(z, t, s, test, p, rows)
        timing(z, t, s, test, m, rows)
        alerts(z, t, s, test, p, rows)
        if s == "strict":
            assert test.all()
            archive(z, t, p, m)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    print(
        df.query("task=='one' and scope=='all' and ref=='hard'")[
            ["split", "n", "hits", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "irokocue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
