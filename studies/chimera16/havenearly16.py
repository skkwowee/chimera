"""Forecast first gun damage and the next gun kill from regular preplant pauses.

All data are from 83 development demos. Use the fixed grovespace focus
band of less than 1200 route units from a mobile carrier to the closer
site. Unheld clocks remain in training and in the all-clocks comparison.

First model the 192 ticks after the pause. Estimate no kill, a first
kill by the damaging side, or one by the opposing side given each
hypothetical first damaging edge. The two events can involve different
players. Fit on observed training events with fractional tie weights.
Integrate held edgevalue predictions over the living pairs. Damage and
kill ties use the outer product of side shares. Their seven joint states
are neither, T damage only, CT damage only, then TT, TCT, CTT and CTCT.
Wrong assigns conversion features from live teammates. Flat uses the
training transition rate. Clock is a reference using the triggerjoint
first kill timing forecast and a training fraction for its partial bin.

Direct is the regular state logistic forecast. Compare integrating
actual training branch effects over held damage, kill and joint forecasts.
Passage includes the predicted five-second casualty set and C4 access
and 15-second outcomes. Add and blend explore probability differences.
Boost transfers one half the difference in held logits from direct onto
passage. Support uses the existing focalprice first-gun probabilities
and continuation values, summing over possible second victims and other
deaths. New uses the three-second hit and kill law. Symmetric and reverse
respectively equalize or invert the directions at fixed opening pair
and frequency. Once omits the second firearm death. Wide uses the richer
direct reference. Gate applies the update only near the carrier. Activity
instead takes an equal number of held carrier clocks by five-second fight
probability, a rank comparison. The threshold and half-logit rule transfer
from earlier development studies. The choice of support, alternative gates
and sensitivity checks follow examination of these overlapping forecasts.

Clock weights every pause equally. Round weights series, eligible rounds
within a series and pauses within each round equally. Matched contrasts
use overlap in map, time, win projection and predicted combat rate.
Percentile intervals resample series at fixed held predictions and weights.
These are exploratory forecast comparisons without causal interpretation.
"""

import argparse
import warnings

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from firstrike16 import I, J
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from tidetail16 import intervals
from volleyfirst16 import folds

SPLITS = ("strict", "maps", "teams", "extra")
# N, T or CT. Branches name the side that hit and the side that killed.
HIT = np.array([0, 1, 2, 1, 1, 2, 2])
KILL = np.array([0, 0, 0, 1, 2, 1, 2])
H = np.eye(3)[HIT]
K = np.eye(3)[KILL]
SWAP = [0, 2, 1, 6, 5, 4, 3]


def path(split):
    return OUT / f"havenearly-{split}-local.npz"


def inputs():
    t = read()
    r = t["r"]
    n = len(r)
    with np.load(OUT / "pressgrid-local.npz") as f:
        route = f["dist"][r, :, -1, :, 0]
        held = f["carrier"][r]
        live = f["live"][r]
    assert not np.any(held & ~live)
    d0 = (held[:, None] * route).sum(2)
    focus = np.where(held.any(1), d0.argmin(1), (np.exp(-route[:, :, :5] / 650) * live[:, None, :5]).sum(2).argmax(1))
    distance = np.where(held.any(1), d0.min(1), np.inf)
    near = distance < 1200
    assert len(r) == 24968 and near.sum() == 4370
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        y = f["y"]
        first = f["first"]
    with np.load(OUT / "volleygrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        lead = f["lead"]
        death = f["edge"] * (lead <= 192)[:, None]
    assert np.all(first[lead <= 192] <= lead[lead <= 192])
    assert not np.any((lead <= 192) & (first > 192))
    deaths = death.reshape(n, 2, 25).sum(2)
    hits = y.reshape(n, 2, 25).sum(2)
    target = np.column_stack(
        [1 - hits.sum(1), hits * (1 - deaths.sum(1))[:, None], (hits[:, :, None] * deaths[:, None]).reshape(n, 4)]
    )
    np.testing.assert_allclose(target.sum(1), 1)
    assert (first <= 192).sum() == 5385
    assert (lead <= 192).sum() == 4361
    return t, dict(
        distance=distance,
        near=near,
        focus=focus,
        live=live,
        carrier=held,
        route=route,
        target=target,
        hits=y,
        deaths=deaths,
        first=first,
        lead=lead,
    )


def design(t, g):
    n = len(t["r"])
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        raw = f["state"]
        valid = f["valid"]
        cue = f["cue"]
        face = f["forward"][:, :, 1]
        side = f["side"][:, :, :2].max(2)
    x = g["live"]
    total = x.reshape(n, 2, 5).sum(2)
    c = g["carrier"]
    close = np.exp(-g["route"][np.arange(n), g["focus"]] / 650)
    # Third-player activity enters both as cover and as a competing exchange.
    other = raw[:, :, 2] * (0.25 * raw[:, :, 0] + 0.75 * raw[:, :, 9])
    rivals = other.reshape(n, 10, 5).sum(2)
    around = (other[:, (5 * J + I % 5)]).reshape(n, 10, 5).sum(2)
    slot = rotate(x)
    peer = 5 * slot[:, I] + slot[:, J] % 5
    assert valid[np.arange(n)[:, None], peer][valid].all()
    np.testing.assert_array_equal(valid, np.take_along_axis(x, np.broadcast_to(I, (n, 50)), 1) & x[:, J])
    extras = np.stack(
        [
            c[:, I],
            c[:, J],
            total[:, I // 5],
            total[:, J // 5],
            close[:, I],
            close[:, J],
            rivals[:, I],
            rivals[:, J],
            around[:, I],
            around[:, J],
            face,
            side,
            np.broadcast_to(g["near"][:, None], valid.shape),
            np.broadcast_to(t["left"][:, None], valid.shape),
        ],
        axis=2,
    )
    full = np.concatenate([raw, cue, extras], axis=2).astype("f")
    return full, peer


def train_conversion(g, features):
    # Fit on clocks with a recorded damaging event, weighting admissible
    # first edges and first killer sides fractionally on tied ticks.
    h = g["hits"]
    d = g["deaths"]
    r, i = np.where(h > 0)
    same = d[r, i // 25]
    different = d[r, 1 - i // 25]
    marks = np.column_stack([1 - same - different, same, different])
    u, y = np.where(marks > 0)
    weight = marks[u, y] * h[r[u], i[u]]
    np.testing.assert_allclose(weight.sum(), (h.sum(1) > 0).sum())
    return r[u], features[r[u], i[u]], y, weight


def convert(z, a, b, features, peer, hit):
    r, data, label, w = z
    pick = a[r]
    mean = data[pick].mean(0)
    scale = data[pick].std(0).clip(0.06)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*C.*deprecated", category=FutureWarning)
        m = LogisticRegression(C=0.012, max_iter=160).fit(
            (data[pick] - mean) / scale, label[pick], sample_weight=w[pick]
        )
    assert m.n_iter_.max() < 160
    coef = (m.coef_ / scale).T
    shift = m.intercept_ - mean @ coef
    prob = softmax(features[b] @ coef + shift, axis=2)
    wrong = prob[np.arange(b.sum())[:, None], peer[b]]
    freq = np.bincount(label[pick], weights=w[pick]) / w[pick].sum()

    def mass(q):
        part = (hit[:, :50, None] * q).reshape(-1, 2, 25, 3).sum(2)
        return np.column_stack([hit[:, 50], part[:, :, 0], part[:, 0, 1:], part[:, 1, 2], part[:, 1, 1]])

    return mass(prob), mass(wrong), mass(freq)


def fit_values(x, y, target, a, b, marks):
    # A tied training label contributes the average mark. All hypothetical
    # test values depend on the cutoff design and the candidate mark only.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*C.*deprecated", category=FutureWarning)
        m = fitlog(np.c_[x[a], target[a] @ marks], y[a])
    v = m.coef_[0]
    return expit((x[b] @ v[: x.shape[1]] + m.intercept_[0])[:, None] + marks @ v[x.shape[1] :])


def build(split):
    import time

    d = development()[0]
    t, g = inputs()
    r = t["r"]
    x = t["base"]
    y = t["win"]
    np.testing.assert_array_equal(y, d.win.to_numpy()[r])
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    rows = r[use]

    def archive(model):
        with np.load(OUT / f"{model}-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], rows)
            return dict(f)

    passage = archive("passagevalue")
    edge = archive("edgevalue")
    pulse = archive("pulsewin")
    official = archive("triggerjoint")
    direct = passage["state"]
    np.testing.assert_allclose(edge["base"], direct, atol=1e-7)
    np.testing.assert_allclose(pulse["direct"], direct, atol=1e-7)
    h = edge["full"]
    q = official["time"].reshape(len(rows), 4, 2, 25).sum(3)
    features, peer = design(t, g)
    z = train_conversion(g, features)
    out = dict(
        direct=direct,
        passage=passage["full"],
        pressure=passage["pressure"],
        late=passage["late"],
        edge=edge["edge"],
        pulse=pulse["mix_timed"],
        trigger=official["win"],
    )
    target = g["target"]
    start = time.perf_counter()
    seen = np.zeros(len(r), bool)
    for it, (a, b) in enumerate(groups):
        assert not np.any(a & b) and not seen[b].any()
        seen[b] = True
        ids = b[use]

        def put(key, val, ids=ids):
            out.setdefault(key, np.zeros((len(ids), *val.shape[1:])))[ids] = val

        full, wrong, flat = convert(z, a, b, features, peer, h[ids])
        for v in (full, wrong, flat):
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-7)
        put("mass", full)
        put("mass_wrong", wrong)
        put("mass_flat", flat)
        dscore = fit_values(x, y, target, a, b, 3 * H[:, 1:])
        kscore = fit_values(x, y, target, a, b, 3 * K[:, 1:])
        jscore = fit_values(x, y, target, a, b, np.c_[2 * H[:, 1:], 3 * K[:, 1:], 1.5 * np.eye(7)[:, 1:]])
        put("values", jscore)
        put("hit", (dscore * full).sum(1))
        put("kill", (kscore * full).sum(1))
        put("joint", (jscore * full).sum(1))
        put("wrong", (jscore * wrong).sum(1))
        put("flat", (jscore * flat).sum(1))
        put("swap", (jscore * full[:, SWAP]).sum(1))
        put("opposite", (jscore * full[:, [0, 1, 2, 4, 3, 6, 5]]).sum(1))
        # A first-kill timing control. Refine the last 160-320 tick interval
        # using the training fraction through 192. Never condition on a held time.
        final = a & (g["lead"] >= 160) & (g["lead"] <= 320)
        fraction = (g["lead"][final] <= 192).mean()
        mass = q[ids, :3].sum(1) + fraction * q[ids, 3]
        ktime = np.c_[1 - mass.sum(1), mass]
        put("ktime", ktime)
        put("clock", (ktime * kscore[:, [0, 3, 4]]).sum(1))
        if it % 20 == 0:
            print(split, it, time.perf_counter() - start, flush=True)
    np.testing.assert_array_equal(seen, use)
    for name in ("hit", "kill", "joint", "flat", "wrong", "swap", "opposite", "clock", "edge"):
        out["add_" + name] = (out["passage"] + 0.5 * (out[name] - direct)).clip(0, 1)
        out["blend_" + name] = (out["passage"] + out[name]) / 2
    out["residual"] = (out["passage"] + out["joint"] - out["kill"]).clip(0, 1)
    out["conversion"] = (out["passage"] + out["joint"] - out["hit"]).clip(0, 1)
    out["contact"] = (out["passage"] + 0.5 * (pulse["timed"] - direct)).clip(0, 1)
    out["backward"] = (out["passage"] + 0.5 * (pulse["flip"] - direct)).clip(0, 1)
    out["counter"] = (out["passage"] + 0.5 * (pulse["wrong"] - direct)).clip(0, 1)
    out["pooled"] = (out["passage"] + 0.5 * (pulse["pool"] - direct)).clip(0, 1)
    amend(split, rows, out, pulse, g, use)
    for v in out.values():
        assert np.isfinite(v).all()
    np.savez_compressed(
        path(split), r=rows, distance=g["distance"][use], near=g["near"][use], target=target[use], **out
    )


def amend(split, rows, out, pulse, g, use):
    from edgejoint16 import combine
    from focalprice16 import forecast, parts, readout
    from scipy.special import logit

    f = readout(split)
    np.testing.assert_array_equal(f["r"], rows)
    law = f["pressure"]
    price = f["values"]
    rate, pair, who = parts(law)
    uniform = combine(rate, pair, np.full_like(who, 0.5))
    reverse = combine(rate, pair, 1 - who)
    support = forecast(law, price)
    np.testing.assert_allclose(support, pulse["pressure"], atol=1e-9)
    direct = out["direct"]
    passage = out["passage"]
    function = dict(
        support=support,
        symmetric=forecast(uniform, price),
        reverse=forecast(reverse, price),
        once=forecast(law, f["once"]),
        neutral=price[:, 50],
        wide=f["wide"],
        attack=forecast(f["attack"], price),
        state=passage,
        continuation=pulse["pool"],
        gun=pulse["gun"],
        timed=pulse["timed"],
        new=out["joint"],
        swapped=out["swap"],
        simple=out["kill"],
        uncertain=out["wrong"],
    )

    def correct(candidate, anchor=direct, amount=0.5):
        score = logit(passage) + amount * (logit(candidate.clip(1e-8, 1 - 1e-8)) - logit(anchor.clip(1e-8, 1 - 1e-8)))
        return expit(score)

    for key, v in function.items():
        out["boost_" + key] = correct(v)
    for key, amount in (("low", 0.25), ("high", 1.0)):
        out["boost_" + key] = correct(support, amount=amount)
    out["boost_identify"] = correct(support, function["symmetric"])
    out["boost_follow"] = correct(support, function["once"])
    out["boost_residual"] = correct(support, function["wide"])
    out["sharpen"] = expit(logit(passage) * 1.1)
    out["support"] = support
    near = g["near"][use]
    for key in ("support", "symmetric", "once", "wide", "reverse", "new", "gun", "timed"):
        out["gate_" + key] = np.where(near, out["boost_" + key], passage)
    out["rate"] = rate
    out["blank"] = function["neutral"]
    # Rank-only comparison to a pressure selector at identical coverage.
    # This selector uses the held score distribution but no outcomes.
    ix = np.flatnonzero(np.isfinite(g["distance"][use]))
    top = ix[np.argsort(-rate[ix], kind="stable")[: near.sum()]]
    out["gate_activity"] = passage.copy()
    out["gate_activity"][top] = out["boost_support"][top]


def audit(split, frame, loss, near, held, out):
    from order16 import weights

    source = pd.read_csv(OUT / "passagevalue.csv")
    ref = source[(source.split == split) & (source.task == "pre") & (source.model == "full") & (source.ref == "state")]
    assert len(ref) == 1
    groups = frame.groupby(["series", "demo", "round"])
    count = groups.series.transform("size").to_numpy()
    series = frame.groupby("series").series.transform("size").to_numpy()
    rounds = frame.drop_duplicates(["series", "demo", "round"]).groupby("series").size()
    total = frame.series.nunique()
    project = 1 / (count * frame.series.map(rounds).to_numpy() * total)
    np.testing.assert_allclose(project, weights(frame))
    np.testing.assert_allclose(project @ loss["passage"], ref.brier.item(), atol=1e-12, rtol=0)
    rows = []
    for name, w in dict(
        clock=np.ones(len(frame)) / len(frame),
        equal_series=1 / (series * total),
        equal_rounds=1 / (count * groups.ngroups),
        round=project,
    ).items():
        np.testing.assert_allclose(w.sum(), 1)
        base = w @ loss["passage"]
        val = w @ loss["gate_support"]
        rows.append(
            dict(
                split=split,
                scope="all",
                task="audit",
                weighting=name,
                ref="passage",
                model="gate_support",
                n=len(frame),
                n_rounds=groups.ngroups,
                n_series=total,
                base=base,
                score=val,
                gain=base - val,
                near_share=w @ near,
            )
        )
    # Overlap weights based on pre-outcome covariates only.
    arena = pd.factorize(frame["map"])[0]
    stamp = (frame.seconds.to_numpy() // 30).astype(int)
    risk = np.minimum((out["rate"] * 5).astype(int), 4)
    prior = np.minimum((out["passage"] * 5).astype(int), 4)
    strata = ((arena * 5 + stamp) * 5 + risk) * 5 + prior
    index = pd.factorize(frame.series)[0]
    rng = np.random.default_rng(16)
    draws = rng.multinomial(total, np.ones(total) / total, size=10000)
    far = held & ~near
    for name, bins in dict(unmatched=np.zeros(len(frame), int), matched=strata).items():
        a = np.bincount(bins[near], minlength=bins.max() + 1)
        b = np.bincount(bins[far], minlength=bins.max() + 1)

        def mass(mask, count, a=a, b=b, bins=bins, name=name):
            return mask.astype(float) if name == "unmatched" else mask * np.minimum(a, b)[bins] / count[bins].clip(1)

        high = mass(near, a)
        low = mass(far, b)

        def gain(w, error, index=index, draws=draws):
            numerator = draws @ np.bincount(index, w * error)
            denominator = draws @ np.bincount(index, w)
            return w @ error / w.sum(), numerator / denominator

        for model in ("boost_support", "boost_new", "boost_symmetric"):
            error = loss["passage"] - loss[model]
            close, left = gain(high, error)
            distant, right = gain(low, error)
            lo, hi = np.quantile(left - right, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    task="near_minus_far",
                    ref="passage",
                    model=model,
                    n=held.sum(),
                    near_weight=high.sum(),
                    far_weight=low.sum(),
                    base=distant,
                    score=close,
                    gain=close - distant,
                    series_low=lo,
                    series_high=hi,
                )
            )
    return rows


def compare(frame, mask, loss, checks, weighting):
    from order16 import weights

    subset = frame.iloc[mask]
    w = weights(subset) if weighting == "round" else np.full(len(subset), 1 / len(subset))
    np.testing.assert_allclose(w.sum(), 1)
    before = np.column_stack([loss[x][mask] for x, y in checks])
    after = np.column_stack([loss[y][mask] for x, y in checks])
    stats = intervals(subset, w, before - after)
    stats.update(base=w @ before, score=w @ after, gain=w @ (before - after))
    return stats


def summary(split, d):
    with np.load(path(split)) as f:
        out = dict(f)
    r = out.pop("r")
    distance = out.pop("distance")
    target = out.pop("target")
    near = out.pop("near")
    frame = d.iloc[r].reset_index(drop=True)
    held = np.isfinite(distance)
    assert np.array_equal(near, distance < 1200)
    y = frame.win.to_numpy(float)
    masks = {"all": r >= 0, "near": near, "far": held & ~near, "ground": ~held}
    if split == "strict":
        with np.load(OUT / "edgeboard-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            exposed = f["state"][:, :, 13].any(1)
        masks.update(
            near_closed=near & ~exposed,
            near_open=near & exposed,
            near_quiet=near & (out["rate"] < 0.5),
            near_active=near & (out["rate"] >= 0.5),
            inside=distance < 600,
            approach=(distance >= 600) & near,
        )
        # Threshold sensitivity is exploratory.
        for threshold in (800, 1000, 1400, 1600):
            masks[f"within{threshold}"] = distance < threshold
    loss = {key: (v - y) ** 2 for key, v in out.items() if v.ndim == 1 and key != "rate"}
    contrasts = [("direct", m) for m in ("hit", "kill", "clock", "joint", "support", "passage")]
    contrasts += [(x, "joint") for x in ("hit", "kill", "wrong", "flat", "opposite", "swap")]
    contrasts += [
        ("passage", m)
        for m in (
            "joint",
            "add_joint",
            "blend_joint",
            "add_hit",
            "add_kill",
            "add_clock",
            "residual",
            "conversion",
            "pulse",
            "trigger",
            "contact",
            "pooled",
            "support",
            "sharpen",
        )
    ]
    contrasts += [
        ("passage", "boost_" + k)
        for k in (
            "support",
            "new",
            "gun",
            "symmetric",
            "once",
            "wide",
            "state",
            "reverse",
            "timed",
            "attack",
            "continuation",
            "high",
            "low",
            "identify",
            "follow",
            "residual",
        )
    ]
    contrasts += [
        ("boost_" + k, "boost_support")
        for k in ("new", "symmetric", "once", "wide", "state", "reverse", "neutral", "gun", "attack", "continuation")
    ]
    gates = [
        ("passage", "gate_" + k)
        for k in ("support", "new", "symmetric", "reverse", "once", "wide", "activity", "gun", "timed")
    ]
    gates += [
        (k, "gate_support") for k in ("gate_activity", "boost_support", "gate_symmetric", "gate_once", "gate_reverse")
    ]
    short = [
        ("passage", "boost_support"),
        ("boost_symmetric", "boost_support"),
        ("direct", "joint"),
        ("passage", "boost_new"),
    ]
    pairs = [("mass_flat", "mass"), ("mass_wrong", "mass")]
    event = {name: ((out[name] - target) ** 2).sum(1) for name in ("mass", "mass_wrong", "mass_flat")}
    kill = {name: (((out[name] - target) @ K) ** 2).sum(1) for name in event}
    kill["clock"] = ((out["ktime"] - target @ K) ** 2).sum(1)
    rows = audit(split, frame, loss, near, held, out)

    def report(scope, mask, task, bank, checks, weighting="clock"):
        result = compare(frame, mask, bank, checks, weighting)
        for j, (a, b) in enumerate(checks):
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    weighting=weighting,
                    ref=a,
                    model=b,
                    n=mask.sum(),
                    **{k: v[j] for k, v in result.items()},
                )
            )

    for scope, mask in masks.items():
        core = scope in ("all", "near", "far", "ground")
        checks = (contrasts if core else short) + (gates if scope == "all" else [])
        report(scope, mask, "win", loss, checks)
        if core:
            report(scope, mask, "transition", event, pairs)
            report(scope, mask, "kill", kill, pairs + [("clock", "mass")])
            brief = short + (gates if scope == "all" else [])
            report(scope, mask, "win", loss, brief, "round")
            nll = {key: -np.log(np.where(y, v, 1 - v).clip(min=1e-10)) for key, v in out.items() if v.ndim == 1}
            report(scope, mask, "nll", nll, brief)
            for name in ("direct", "joint", "passage", "boost_support", "gate_support"):
                p = out[name][mask]
                obs = y[mask]
                bucket = np.minimum((p * 10).astype(int), 9)
                ece = np.abs(np.bincount(bucket, weights=obs - p)).sum() / len(p)
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        task="calibration",
                        model=name,
                        n=len(p),
                        forecast=p.mean(),
                        observed=obs.mean(),
                        ece=ece,
                        shift=np.abs(p - out["passage"][mask]).mean(),
                        rmse=np.sqrt(((obs - p) ** 2).mean()),
                    )
                )
    return rows


def score():
    d = development()[0]
    df = pd.DataFrame([row for split in SPLITS for row in summary(split, d)])
    df.to_csv(OUT / "havenearly.csv", index=False, float_format="%.10f")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--split", choices=SPLITS)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    if args.split:
        build(args.split)
    else:
        if not args.score:
            for split in SPLITS:
                build(split)
        score()


if __name__ == "__main__":
    main()
