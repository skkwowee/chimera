"""Quince. Can first-hit timing correct overconfident hidden-attacker calls?

Primary fixed before scoring. Reuse every Pecan preplant development
recipient with no static body ray in either direction to any enemy and
at least two opponents within 800 units. One row per pause and eligible
recipient. Score the six-state first incoming opposing firearm damage
label. A unique nearby source at +64..192 ticks names that enemy. Use
the null state for earlier, tied, distant and absent first hits.

Model hazards in 1..63,64..127,128..192 ticks separately conditional on
no earlier incoming damage. Count ALL initial hits, including outside
range and ties. At inference integrate these possible histories from the
original pause without observing future damage or the length of the round.
A separate multinomial fit assigns any resulting +64..192 mass to a
nearby attacker or the out-of-range/tied state. This head sees only
training rows with a hit during the requested interval. Use equal-direction
path summaries for timing and movement-weighted paths for identity. Compare
against the previous Pecan Flat fit and a matched direct occurrence model
using the very same identity distribution. Positive gains lower summed
six-state Brier on strict held series. All other comparisons exploratory.

Timing fits one logistic per interval using maximum, total and closest
opponent summaries, Pecan's motion, health, cue, roster and projected
line features and a log1p transform on ten times the path weights.
Use ridge 80 with centered scaled inputs clipped at six and an unpenalized
intercept. Identity uses variable-choice softmax at ridge 100, with the
same scaling procedure on the eligible late-hit training rows only. A
candidate without a possible path can still receive probability mass.
Techniques estimate replay risk from spectator data. They cannot establish
what any player saw, heard, planned, or would have done differently.

Merged combines the last two hazard intervals after early survival. Ignore
omits that survival factor. Swapped reverses hazard order. Split estimates
identity separately in each late bin. Time_fan changes direction weights in
the timing head. Time_base omits the new joint path summaries. Equal and
Reverse use uniform and reversed heading weights for source choice only.
Wrong cyclically reassigns the projected signals among nearby attackers,
preserving other candidate-specific controls. Flat, Fan and Base are the
previous Pecan direct fits. Strict scores use Pecan's saved archive and
transfer scores refit. Compose uses Flat event probability and Fan relative
name weights. Cap additionally limits event probability to one third,
a post hoc reference after Pecan. Classic_names uses Fan relative names
with the new hazard model's exact non-null marginal.

Nested and Tail are exploratory responses to high-confidence error. Each
outer fold splits its own training series into two groups, sorted by size
and allocated alternately. Refit the entire hazard and identity pipeline
on each group to score the other group. Learn calibrators from these
inner predictions only. Nested corrects the non-null log odds by intercept
and slope centered at -2.5 and fits an identity power on true events. Tail
directly calibrates correctness of the highest candidate. Above 10%, fit
a continuous logistic slope constrained to [0,1] with the 10% anchor fixed.
Apply the same reduction factor to all named probabilities, restoring the
balance to null. All calibration parameters shrink toward no adjustment
with penalty 20. The decision to test Tail follows earlier development
results, outside the fixed primary comparison.

Strict excludes held teams, map and event. Maps, teams and extra refits
overlap with strict. Intervals resample whole series with forecasts held
fixed. High refers to Pecan Flat top name at least .20. ECE and top ECE
respectively use ten equal probability bins for any qualifying hit and for
the chosen name. Calibration rows pool the top tail at .4. Timing rows
measure conditional hazards among those still at risk at each interval.

Calls take the highest named attacker probability at the first qualifying
clock per round. Matched chooses the same first recipient and clock for
all models where Flat or Hazard reaches the threshold. Volume100 and
Volume250 retrospectively set a separate threshold from round maxima.
Too early counts otherwise-correct sources before one second. Earlier_any
counts early hits by any source. Clean requires a correct call before the
recipient's own first outgoing hit. Fatal requires the named opponent to
kill the recipient by +320 ticks. First_global requires the correct call
be the unique first damage across all players. All damage here refers to
opposing firearm HP damage. Lead is measured among correct calls. Raw
forecasts and future labels stay in development-only anonymous archives.
"""

import numpy as np
import pandas as pd
from history16 import OUT
from irokocue16 import logistic
from nyssacue16 import law
from pecancue16 import fit as pecan
from pecancue16 import read
from scipy.special import expit
from teakcue16 import stats


def data():
    c, x, y = read()
    u = c["u"]
    w = c["w"]
    n = len(c["r"])
    with np.load(OUT / "islegrid-local.npz") as f:
        np.testing.assert_array_equal(c["allrows"], f["r"])
        c["flags"] = {
            k: (f[k + "_train"][:, c["k"]], f[k + "_test"][:, c["k"]]) for k in ("strict", "maps", "teams", "extra")
        }
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(c["allrows"], f["r"])
        c["global"] = f["first"][c["k"]]
        c["unique"] = f["top"][c["k"]].sum(1) == 1
    assert (c["lead"] >= c["global"]).all()
    assert (u[1:] >= u[:-1]).all()
    start = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    assert len(start) == n
    b = x["base"]

    def peak(q):
        return np.maximum.reduceat(q, start, axis=0)

    def total(q):
        return np.add.reduceat(q, start, axis=0)

    # Positions in Pecan Base. All measured at the pause.
    near = b[:, 6]
    shoot = b[:, 7]
    recipient = b[:, 8]
    contact = shoot * recipient
    direct = np.c_[
        b[start, :4],
        c["valid"].sum(1),
        peak(near),
        total(near),
        -peak(-b[:, 5]),
        peak(shoot),
        peak(recipient),
        peak(contact),
        peak(near * shoot),
        peak(b[:, 12]),
        peak(b[:, 13]),
        b[start, 14],
        b[start, 16],
        peak(b[:, 17]),
        b[start, 18],
        peak(b[:, 19]),
        b[start, 20],
        peak(b[:, 21]),
        b[start, 22],
        peak(b[:, 23:27]),
        peak(b[:, 27]),
        b[start, 28],
        peak(b[:, 29]),
        peak(b[:, 30]),
        peak(b[:, 31:35]),
        peak(b[:, 35:39]),
        peak(b[:, 39:43]),
    ]

    def matrix(k):
        if k == "base":
            return direct.astype(float)
        q = x[k][:, -8:]
        geo = np.log1p(10 * q)
        return np.c_[direct, peak(geo), total(geo[:, 0]), peak(geo[:, 0] * shoot), peak(geo[:, 0] * near)].astype(float)

    timing = {k: matrix(k) for k in ("base", "flat", "fan")}
    identity = {k: np.c_[b, np.log1p(10 * x[k][:, -8:])].astype(float) for k in ("fan", "flat", "back", "wrong")}
    lead = c["lead"]
    c["bin"] = np.searchsorted([63, 127, 192], lead)
    c["late"] = (lead >= 64) & (lead <= 192)
    assert (c["late"] == (lead < 193) & (lead >= 64)).all()
    assert (c["valid"][u, w]).all()
    return c, x, y, timing, identity


def normalize(x, train):
    raw = x[train]
    mu = raw.mean(0)
    sd = raw.std(0)
    return np.c_[np.ones(len(x)), ((x - mu) / np.where(sd > 1e-7, sd, 1)).clip(-6, 6)]


def conditional(x, train, held, c, label, penalty=100):
    u, w = c["u"], c["w"]
    k = train[u]
    h = held[u]
    sel = u[k]
    f = normalize(x, k)
    t = (label[sel] == w[k]).astype(float)
    coef = law(f[k], sel, t, penalty)
    p = np.zeros((len(label), 6))
    p[held, 5] = 1
    p[u[h], w[h]] = np.exp((f[h] @ coef).clip(-40, 40))
    p[held] /= p[held].sum(1, keepdims=True)
    return p[held]


def odds(x, train, held, y, penalty=80):
    f = normalize(x, train)
    return expit(f[held] @ logistic(f[train], y[train], penalty=penalty))


def first_hazard(x, train, held, period):
    return np.column_stack([odds(x, train & (period >= k), held, period == k) for k in range(3)])


def mass(h):
    security = np.c_[np.ones(len(h)), (1 - h).cumprod(1)]
    p = np.c_[security[:, :3] * h, security[:, 3]]
    np.testing.assert_allclose(p.sum(1), 1.0)
    return p


def allocate(q, occurrence):
    p = q[:, :5] * occurrence[:, None]
    return np.c_[p, 1 - p.sum(1)]


def recalibrate(p, params):
    intercept, slope, temperature = params
    event = p[:, :5].sum(1).clip(1e-10, 1 - 1e-10)
    logit = np.log(event / (1 - event))
    adjusted = expit(intercept + logit + (slope - 1) * (logit + 2.5))
    q = p[:, :5] ** temperature
    return allocate(q / q.sum(1, keepdims=True), adjusted)


def calibrator(c, y, timing, identity, train):
    """Nested held-series calibration on the outer training rows only."""
    series = c["frame"].series.to_numpy()
    ids, count = np.unique(series[train], return_counts=True)
    left = np.isin(series, ids[np.argsort(-count, kind="stable")[::2]])
    score = np.zeros((len(train), 6))
    for group in (left, ~left):
        learn = train & ~group
        held = train & group
        assert not set(series[learn]) & set(series[held])
        q = conditional(identity["fan"], learn & c["late"], held, c, y["inc"])
        h = first_hazard(timing["flat"], learn, held, c["bin"])
        score[held] = allocate(q, mass(h)[:, 1:3].sum(1))
    assert np.allclose(score.sum(1), train)
    event = score[train, :5].sum(1).clip(1e-10, 1 - 1e-10)
    logit = np.log(event / (1 - event))
    target = y["inc"][train] < 5
    design = np.c_[np.ones(len(logit)), logit + 2.5]
    correction = np.zeros(2)
    for _ in range(12):
        chance = expit(logit + design @ correction)
        grad = design.T @ (chance - target) + 20 * correction
        h = design.T @ (design * (chance * (1 - chance))[:, None]) + np.eye(2) * 20
        change = np.linalg.solve(h, grad)
        correction -= change
        if abs(change).max() < 1.0e-8:
            break
    # Fit the conditional identity power on just the named training events.
    valid = train & (y["inc"] < 5)
    q = score[valid, :5]
    y_slot = y["inc"][valid]
    logp = np.log(q.clip(1.0e-12))
    observed = logp[np.arange(len(q)), y_slot]
    t = 1.0
    for _ in range(16):
        weights = q**t
        weights /= weights.sum(1, keepdims=True)
        mu = (weights * logp).sum(1)
        g = (mu - observed).sum() + 20 * (t - 1)
        h = (weights * (logp - mu[:, None]) ** 2).sum() + 20
        t = np.clip(t - g / h, 0.25, 2.5)
        if abs(g / h) < 1.0e-8:
            break
    # Upper-tail correction fitted to the score of the selected name.
    pick = score[train, :5].argmax(1)
    top = score[train, :5].max(1).clip(1.0e-10, 1 - 1.0e-10)
    logits = np.log(top / (1 - top))
    excess = np.maximum(logits - np.log(0.1 / 0.9), 0)
    observed = pick == y["inc"][train]
    change = 0.0
    for _ in range(12):
        q = expit(logits + change * excess)
        grad = excess @ (q - observed) + 20 * change
        h = (excess**2) @ (q * (1 - q)) + 20
        nxt = np.clip(change - grad / h, -1.0, 0.0)
        if abs(nxt - change) < 1.0e-8:
            break
        change = nxt
    return (correction[0], 1 + correction[1], t), change


def reduce_tail(p, change):
    top = p[:, :5].max(1).clip(1.0e-10, 1 - 1.0e-10)
    logits = np.log(top / (1 - top))
    excess = np.maximum(logits - np.log(0.1 / 0.9), 0)
    ratio = expit(logits + change * excess) / top
    return allocate(p, ratio)


def fits(c, y, timing, identity, split):
    tr, te = c["flags"][split]
    n = len(c["r"])
    test = te.any(0)
    period = c["bin"]
    names = {"fan": np.zeros((n, 6))}
    occurrence = {"flat": np.zeros((n, 3))}
    for k in ("flat", "back", "wrong"):
        names[k] = np.zeros((n, 6))
    if split == "strict":
        for k in ("fan", "base"):
            occurrence[k] = np.zeros((n, 3))
    direct = np.zeros(n)
    merged = direct.copy()
    timed = np.zeros((n, 2, 6))
    nested = np.zeros((n, 6))
    tail = np.zeros_like(nested)
    for train, held in zip(tr, te, strict=True):
        assert not (train & held).any()
        if not held.any():
            continue
        for key, q in names.items():
            q[held] = conditional(identity[key], train & c["late"], held, c, y["inc"])
        for key, p in occurrence.items():
            p[held] = first_hazard(timing[key], train, held, period)
        direct[held] = odds(timing["flat"], train, held, c["late"])
        merged[held] = odds(timing["flat"], train & (period > 0), held, c["late"])
        params, change = calibrator(c, y, timing, identity, train)
        broad = mass(occurrence["flat"][held])[:, 1:3].sum(1)
        nested[held] = recalibrate(allocate(names["fan"][held], broad), params)
        tail[held] = reduce_tail(allocate(names["fan"][held], broad), change)
        if split == "strict":
            for k in (1, 2):
                timed[held, k - 1] = conditional(identity["fan"], train & (period == k), held, c, y["inc"])
    h = occurrence["flat"]
    p = mass(h)
    late = p[:, 1:3].sum(1)
    proposals = dict(
        hazard=allocate(names["fan"], late),
        direct=allocate(names["fan"], direct),
        merged=allocate(names["fan"], merged * (1 - h[:, 0])),
    )
    proposals["nested"] = nested
    proposals["tail"] = tail
    proposals.update(
        equal=allocate(names["flat"], late),
        wrong=allocate(names["wrong"], late),
        reverse=allocate(names["back"], late),
        ignore=allocate(names["fan"], merged),
    )
    if split == "strict":
        for k in ("fan", "base"):
            proposals["time_" + k] = allocate(names["fan"], mass(occurrence[k])[:, 1:3].sum(1))
        proposals["swapped"] = allocate(names["fan"], mass(h[:, ::-1])[:, 1:3].sum(1))
        q = (p[:, 1:3, None] * timed).sum(1)
        q[:, 5] += 1 - late
        proposals["split"] = q
    for q in proposals.values():
        np.testing.assert_allclose(q[test].sum(1), 1)
        assert (q[test] >= -1e-12).all()
        assert (q[:, :5][~c["valid"]] == 0).all()
    return proposals, test, p, h


def references(c, x, y, split, pred, test):
    if split == "strict":
        with np.load(OUT / "pecancue-local.npz") as a:
            for k in ("r", "i", "enemy", "valid", "incoming"):
                np.testing.assert_array_equal(a[k], c[k])
            for name in ("base", "flat", "fan"):
                pred[name] = a["inc_" + name]
    else:
        bank, valid = pecan(c, {k: x[k] for k in ("base", "fan", "flat")}, {"inc": y["inc"]}, split)
        np.testing.assert_array_equal(valid, test)
        pred.update(bank["inc"])
    names = pred["fan"][:, :5]
    normalized = names / names.sum(1, keepdims=True).clip(1e-15)
    flat = pred["flat"][:, :5].sum(1)
    pred["cap"] = allocate(normalized, np.minimum(flat, 1 / 3))
    pred["compose"] = allocate(normalized, flat)
    pred["classic_names"] = allocate(normalized, 1 - pred["hazard"][:, 5])
    for q in pred.values():
        q[~test] = 0
        assert np.allclose(q.sum(1), test.astype(float))


def metrics(c, y, split, pred, test, rows):
    frame = c["frame"]
    label = y["inc"]
    pairs = [(k, "hazard") for k in pred if k != "hazard"] + [
        ("flat", "merged"),
        ("cap", "merged"),
        ("flat", "nested"),
        ("direct", "nested"),
        ("cap", "nested"),
        ("flat", "tail"),
        ("cap", "tail"),
        ("direct", "tail"),
    ]
    scope = {"all": test}
    if split == "strict":
        first = ~frame.assign(person=c["i"]).duplicated(["series", "demo", "round", "person"]).to_numpy()
        scope.update(
            first=first,
            exclude_dust=frame["map"].to_numpy() != "dust2",
            crowded=c["valid"].sum(1) > 2,
            high=pred["flat"][:, :5].max(1) >= 0.2,
        )
    for key, m in scope.items():
        d = frame.iloc[m]
        true = np.eye(6)[label[m]]
        yes = label[m] < 5

        def losses(q, d=d, true=true, yes=yes):
            chance = 1 - q[:, 5]
            l = (q * true).sum(1)
            selected = q[:, :5].argmax(1)
            named = q[:, :5].max(1)
            right = (selected == true.argmax(1)).astype(float)

            def calibration(v, t):
                return abs(np.bincount((v * 10).astype(int).clip(0, 9), v - t)).sum() / len(v)

            return dict(
                score=((q - true) ** 2).sum(1),
                brier=((chance - yes) ** 2).mean(),
                nll=-np.log(l.clip(1e-12)).mean(),
                assign=-np.log((l[yes] / chance[yes].clip(1e-12)).clip(1e-12)).mean(),
                ece=calibration(chance, yes),
                named_ece=calibration(named, right),
                forecast=chance.mean(),
                right=right,
                top=named.mean(),
            )

        stats_ = {k: losses(q[m]) for k, q in pred.items()}
        for ref, name in pairs:
            if key != "all" and (ref not in ("flat", "direct") or name != "hazard"):
                continue
            b = stats_[ref]
            a = stats_[name]
            delta = b["score"] - a["score"]
            rows.append(
                dict(
                    task="source",
                    split=split,
                    scope=key,
                    ref=ref,
                    model=name,
                    n=len(d),
                    series=d.series.nunique(),
                    events=yes.sum(),
                    rate=yes.mean(),
                    base=b["score"].mean(),
                    score=a["score"].mean(),
                    gain=delta.mean(),
                    ref_forecast=b["forecast"],
                    forecast=a["forecast"],
                    ref_marginal=b["brier"],
                    marginal=a["brier"],
                    ref_ece=b["ece"],
                    ece=a["ece"],
                    ref_top_ece=b["named_ece"],
                    top_ece=a["named_ece"],
                    ref_log=b["nll"],
                    log=a["nll"],
                    ref_assign=b["assign"],
                    assign=a["assign"],
                    ref_acc=b["right"][yes].mean(),
                    accuracy=a["right"][yes].mean(),
                    **stats(d, delta),
                )
            )
            if key == "all" and ref in ("flat", "direct", "cap"):
                print(
                    split,
                    ref,
                    name,
                    np.round(
                        [
                            b["score"].mean(),
                            a["score"].mean(),
                            delta.mean(),
                            rows[-1]["series_low"],
                            rows[-1]["series_high"],
                        ],
                        6,
                    ),
                    flush=True,
                )
            if key == "all" and ref in ("flat", "fan", "reverse", "wrong", "equal"):
                gain = a["right"][yes] - b["right"][yes]
                rows.append(
                    dict(
                        task="choice",
                        split=split,
                        scope=key,
                        ref=ref,
                        model=name,
                        n=yes.sum(),
                        base=b["right"][yes].mean(),
                        score=a["right"][yes].mean(),
                        gain=gain.mean(),
                        **stats(d.iloc[yes], gain),
                    )
                )


def temporal(c, split, test, mass, hazards, rows):
    for j in range(3):
        m = test & (c["bin"] >= j)
        t = c["bin"][m] == j
        q = hazards[m, j]
        rows.append(
            dict(
                task="timing",
                split=split,
                scope=("early", "middle", "late")[j],
                n=m.sum(),
                events=t.sum(),
                rate=t.mean(),
                forecast=q.mean(),
                marginal=((t - q) ** 2).mean(),
                ece=abs(np.bincount((10 * q).astype(int).clip(0, 9), q - t)).sum() / len(t),
            )
        )
    truth = np.eye(4)[c["bin"][test]]
    p = mass[test]
    rows.append(
        dict(
            task="timing",
            split=split,
            scope="joint",
            n=test.sum(),
            score=((p - truth) ** 2).sum(1).mean(),
            log=-np.log((p * truth).sum(1).clip(1e-12)).mean(),
        )
    )


def calls(c, y, split, test, pred, rows):
    d = c["frame"]
    rd = d.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    top = {k: q[:, :5].max(1) for k, q in pred.items()}

    def earliest(v, threshold):
        ix = np.flatnonzero(test & (v >= threshold))
        order = ix[np.lexsort((c["i"][ix], -v[ix], sec[ix], rd[ix]))]
        return order[np.unique(rd[order], return_index=True)[1]]

    def report(idx, name, scope, level):
        if len(idx) == 0:
            return
        p = pred[name][idx, :5]
        chosen = p.argmax(1)
        correct = y["inc"][idx] == chosen
        delay = c["lead"][idx]
        game = c["global"][idx]
        fatal = y["later"][idx] == chosen
        clean = y["clean"][idx] == chosen
        early = (y["any"][idx] == chosen) & ~correct
        lead = delay[correct]
        rows.append(
            dict(
                task="call",
                split=split,
                scope=scope,
                threshold=level,
                model=name,
                n=len(idx),
                series=d.iloc[idx].series.nunique(),
                events=correct.sum(),
                rate=correct.mean(),
                forecast=top[name][idx].mean(),
                too_early=early.sum(),
                earlier_any=(delay < 64).sum(),
                absent=(delay > 192).sum(),
                wrong=((y["inc"][idx] < 5) & ~correct).sum(),
                clean=clean.sum(),
                first_global=(correct & c["unique"][idx] & (game == delay)).sum(),
                fatal=fatal.sum(),
                median_lead=np.median(lead) / 64 if lead.size else np.nan,
                two_seconds=(lead >= 128).sum(),
            )
        )

    for name in ("flat", "fan", "cap", "direct", "hazard", "merged", "nested", "tail"):
        for level in (0.10, 0.15, 0.20, 0.25, 0.30) if split == "strict" else (0.20,):
            report(earliest(top[name], level), name, "first", level)
        if split == "strict":
            peaks = np.zeros(rd.max() + 1)
            np.maximum.at(peaks, rd, top[name])
            for count in (100, 250):
                level = np.sort(peaks)[-count]
                report(earliest(top[name], level), name, f"volume{count}", level)
    if split != "strict":
        return
    for level in (0.15, 0.20, 0.25):
        idx = earliest(np.maximum(top["hazard"], top["flat"]), level)
        for name in ("flat", "hazard", "wrong", "reverse", "equal", "classic_names"):
            report(idx, name, "matched", level)
    for key in ("flat", "hazard", "direct", "merged", "nested", "tail"):
        q = top[key]
        choice = pred[key][:, :5].argmax(1)
        for k in range(5):
            z = test & (q >= k * 0.1)
            if k < 4:
                z &= q < (k + 1) * 0.1
            if z.any():
                correct = y["inc"][z] == choice[z]
                rows.append(
                    dict(
                        task="calibration",
                        split=split,
                        model=key,
                        threshold=k * 0.1,
                        n=z.sum(),
                        events=correct.sum(),
                        rate=correct.mean(),
                        forecast=q[z].mean(),
                        earlier_any=(c["lead"][z] < 64).sum(),
                    )
                )


def main():
    c, x, y, timing, identity = data()
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        pred, test, p, h = fits(c, y, timing, identity, split)
        references(c, x, y, split, pred, test)
        metrics(c, y, split, pred, test, rows)
        temporal(c, split, test, p, h, rows)
        calls(c, y, split, test, pred, rows)
        fields = {k: c[k][test] for k in ("r", "i", "enemy", "valid", "incoming", "outgoing", "death", "killer")}
        np.savez(
            OUT / f"quincecue-{split}-local.npz",
            **fields,
            **{k: q[test] for k, q in pred.items()},
            timing=p[test],
            hazards=h[test],
        )
    pd.DataFrame(rows).to_csv(OUT / "quincecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
