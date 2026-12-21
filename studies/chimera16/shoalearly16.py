"""Fit preplant win calibration inside each development training fold.

Use three inner series partitions. Refit a direct logistic state model
within each one, then estimate the logit adjustments with the pooled
inner predictions and labels. Clock uses all pauses equally. Review
gives training series, rounds and clocks equal weight hierarchically.
Only at application time do we take the same outer test Quay estimates
and adjust their logits. No saved held predictions train these fits.
Keep the four Quay flow masses fixed and enforce their implied winner
bounds. This transfer assumes comparable calibration error in a simpler
surrogate and a tactical model. It is an experiment, not a refit of Quay.

'level' is primary. Fit one shrunken logit slope for each possible size
of the smaller surviving team, without imposing a threshold. 'choose'
learns a cutoff and slope from the same inner predictions. 'short'
fixes Reed's two-player cutoff and learns the slope. The Reed comparator
'slope20' retains its previously inspected rule. Other structural tests
use exact surviving T and CT counts, time left and score confidence.
'race' adds the log odds of T winning if independent fair duels continued
until one side was eliminated. This is only a nonlinear roster feature.
'strength' adds role asymmetry and preparedness. 'prior' substitutes
one-second-old poses and equipment at the same current roster size.

After seeing poor transfer of the primary slopes, test the difference
between the slopes for sparse and fuller teams. 'step' selects one cut
from 1..4 by penalized inner likelihood, applying only that difference
when below or at the cut. 'step2' fixes Reed's previous threshold but
estimates the premium. 'jump' estimates the cut by the largest adjacent
slope decline. 'inverse', 'pair', 'linear', 'shape' and 'order' transfer
only changes in the slope as teams deplete, anchored to a 5v5. The
inverse basis uses the reciprocal of the smaller team's size. 'pair'
averages both reciprocals. 'order' also allows time, predicted score
and alignment with numerical advantage to modify the slope.

For exact zero adjustments, retain original probabilities so floating
point noise does not count as series wins.

The scores are development comparisons after earlier exploratory work.
Series intervals condition on fitted forecasts and exclude selection.
Run --split for each of strict, maps, teams, extra and then --score.
"""

import argparse
import time

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelearly16 import odds, solve
from larchearly16 import LINK, WIN, joint
from order16 import weights
from passagegrid16 import read
from scipy.special import betainc, expit
from tidetail16 import intervals


def path(s):
    return OUT / f"shoalearly-{s}-local.npz"


def setup():
    d, h = development()[:2]
    data = read()
    r = data["r"]
    n = len(r)
    frame = d.iloc[r].reset_index(drop=True)
    pose = h[r, -3::2]
    live = pose[:, 1, :, 5] > 0
    assert (live <= (pose[:, 0, :, 5] > 0)).all()
    count = live.reshape(n, 2, 5).sum(2)
    assert (count > 0).all()
    now = frame.seconds.to_numpy()
    left = 115 - now
    y = frame.win.to_numpy(int)
    with np.load(OUT / "pressgrid-local.npz") as f:
        np.testing.assert_array_equal(live, f["live"][r])
        route = f["dist"][r, :, -2:, :, 0]
    weapon = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -3::2]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -3::2]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -3::2]
        blind = f["flash"][r, -3::2] > 0
    team = np.arange(10) // 5
    row = np.arange(n)
    foe = live[:, None] & live[:, :, None] & (team[:, None] != team)
    t, ct = count.T
    low = np.minimum(t, ct)
    late = np.exp(-left / 22)
    race = odds(betainc(ct, t, 0.5))
    assert np.all((race > 0) == (t > ct))

    def profile(k):
        hp = pose[:, k, :, 5] / 100
        gear = (pose[:, k, :, 7] / 5000).clip(0, 1)
        equip = weapon[:, k]
        ready = (equip[:, :, 0] >= 4) & (equip[:, :, 1] > 0) & (equip[:, :, 2] == 0) & ~blind[:, k]
        cover = inv[:, k, :, 1:6].sum(2) / 4
        carrier = (inv[:, k, :, 0] > 0) & live
        threat = (seen[:, k] & foe & ready[:, :, None]).any(1)
        power = (0.2 + 0.35 * hp + 0.3 * gear + 0.15 * ready) * live
        presence = np.exp(-route[:, :, k] / 850) * live[:, None]
        focus = np.where(
            carrier.any(1), (carrier[:, None] * presence).sum(2).argmax(1), presence[:, :, :5].sum(2).argmax(1)
        )
        near = presence[row, focus]

        def sum2(v):
            return (v * live).reshape(n, 2, 5).sum(2)

        def margin(v):
            return v[:, 0] - v[:, 1]

        def mean(v):
            return margin(sum2(v) / count)

        gear_gap = mean(gear)
        health = mean(hp)
        exposure = mean(threat)
        total = sum2(power)
        effective = total**2 / sum2(power**2)
        gap = margin(np.log(total / count))
        joint = margin(sum2(near * power))
        mixed = np.c_[sum2(ready), sum2(cover), sum2(threat), total, sum2(near * power), sum2(threat * power)]
        strength = np.c_[
            gear_gap,
            health,
            mean(ready),
            mean(cover),
            exposure,
            gap,
            margin(effective - count),
            joint,
            mean(near * power),
            margin(total) * (1 / low),
            margin(sum2(threat * power) / total),
            (gear_gap + health) * (1 / low),
            margin(sum2(power * near) * late[:, None]),
            mean(cover) * late,
            mean(near * ready),
            mean(threat * (~ready)),
        ]
        return strength, mixed

    strength, mixed = profile(1)
    old, _ = profile(0)
    # Keep the surrogate moderate in size. Its features are observable
    # at the forecast, with no conditional branch labels or fitted priors.
    x = np.c_[data["base"], data["end"], mixed].astype("f")
    assert np.isfinite(x).all()
    return dict(
        r=r,
        frame=frame,
        x=x,
        y=y,
        low=low,
        t=t,
        ct=ct,
        race=race,
        late=late,
        age=now / 100,
        strength=strength,
        prior=old,
    )


def crossfit(x, series, target, weight):
    # The caller materializes only outer training rows.
    ids = pd.factorize(series)[0] % 3
    assert np.unique(ids).size == 3
    forecasts = np.full((len(x), 2), np.nan)
    for fold in range(3):
        a = ids != fold
        b = ~a
        assert not set(series[a]) & set(series[b])
        m = x[a].mean(0)
        sd = x[a].std(0).clip(0.07)
        v = ((x - m) / sd).clip(-5, 5)
        tr = v[a]
        for i, w in enumerate(weight):
            co = solve(tr, target[a], w[a], 55)
            forecasts[b, i] = v[b] @ co[:-1] + co[-1]
    assert np.isfinite(forecasts).all()
    return forecasts


def design(z, idx, logit):
    t, ct = z["t"][idx], z["ct"][idx]
    lo = z["low"][idx]
    hi = np.maximum(t, ct)
    day = z["age"][idx]
    late = z["late"][idx]
    l = logit
    lm = l[:, None] * np.eye(5)[lo - 1]
    table = l[:, None] * np.eye(25)[5 * (t - 1) + ct - 1]
    minimum = (5 - lo) / 4
    elapsed = day - 0.5
    signed = z["race"][idx]
    decisive = np.tanh(abs(l) / 2)
    short = l * (lo <= 2)
    # A changing slope as rosters empty, optionally with a separate
    # premium on having a numerical edge after controlling the logit.
    smooth = np.c_[
        l,
        minimum * l,
        (1 / lo) * l,
        (5 - hi) * l / 4,
        elapsed * l,
        late * l,
        minimum * elapsed * l,
        l * decisive,
        l * decisive * minimum,
        l * (t > ct),
        l * (t < ct),
    ]
    race = np.c_[
        smooth,
        signed,
        signed * minimum,
        signed * (1 / hi),
        signed * late,
        signed * elapsed,
        signed * decisive,
        (t - ct) / 2,
        (t == ct) * l,
        (1 / t - 1 / ct),
        late,
        late * minimum,
        elapsed,
        np.ones(len(l)),
    ]
    # A continuous inverse-size premium is zero at full strength.
    # 'pair' averages depletion on both sides instead of focusing on
    # the thin side. 'order' includes exact strength asymmetries and
    # urgency. Zero the full-strength slope at application only.
    drain = (1 / lo - 0.2) / 0.8
    pair = (1 / t + 1 / ct - 0.4) / 1.6
    support = 1 - np.abs(t - ct) / 4
    advantage = np.tanh(l / 2) * np.sign(t - ct)
    fatigue = l * drain
    order = np.c_[
        l,
        fatigue,
        l * minimum,
        fatigue * support,
        fatigue * late,
        fatigue * elapsed,
        fatigue * decisive,
        fatigue * advantage,
    ]
    return dict(
        inverse=np.c_[l, fatigue],
        pair=np.c_[l, l * pair],
        linear=np.c_[l, l * minimum],
        shape=np.c_[l, fatigue, l * minimum],
        order=order,
        global_slope=l[:, None],
        short=short[:, None],
        level=lm,
        cell=table,
        smooth=smooth,
        race=race,
        strength=np.c_[race, z["strength"][idx]],
        prior=np.c_[race, z["prior"][idx]],
        threshold=l[:, None] * (lo[:, None] <= np.arange(1, 6)),
    )


def estimate(x, l, y, w, penalty=90):
    # A log-likelihood calibration fit with fixed surrogate offset l.
    b = np.zeros(x.shape[1])
    ridge = penalty * np.eye(len(b))
    for _ in range(7):
        p = expit(l + x @ b)
        score = x.T @ (w * (y - p)) - penalty * b
        fisher = x.T @ ((w * p * (1 - p))[:, None] * x)
        step = np.linalg.solve(fisher + ridge, score)
        b += step
        if abs(step).max() < 1e-7:
            break
    return b


def calibrate(bank, score, y, w):
    name = (
        "global_slope",
        "short",
        "level",
        "cell",
        "smooth",
        "race",
        "strength",
        "inverse",
        "pair",
        "linear",
        "shape",
        "order",
    )
    fit = {k: estimate(bank[k], score, y, w) for k in name}
    fit["broad"] = estimate(bank["level"], score, y, w, 300)
    fit["light"] = estimate(bank["level"], score, y, w, 25)
    held = bank["threshold"]
    loss = []
    co = []
    for j in range(5):
        b = estimate(held[:, j : j + 1], score, y, w)
        adjusted = score + held[:, j] * b[0]
        loss.append(w @ (np.logaddexp(adjusted, 0) - y * adjusted))
        co.append(b[0])
    choose = np.argmin(loss)
    fit["choose"] = np.eye(5)[choose] * co[choose]
    # Profile a nuisance global temperature before deciding if and
    # where the slope changes. A positive transfer sharpens relative
    # to the same surrogate on fuller teams. Do not copy its global
    # over- or underconfidence into the tactical outer model.
    ll = []
    estimates = []
    for j in range(4):
        u = np.c_[held[:, j], score - held[:, j]]
        b = estimate(u, score, y, w)
        eta = score + u @ b
        ll.append(w @ (np.logaddexp(eta, 0) - y * eta) + 45 * b @ b)
        estimates.append(b)
    idx = int(np.argmin(ll))
    left, right = estimates[idx]
    fit["step"] = np.array([idx + 1, left, right])
    fit["step2"] = estimates[1]
    fit["step3"] = estimates[2]
    return fit


def fit(z, s):
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        train, test = f[s + "_train"], f[s + "_test"]
    names = z["frame"].series.to_numpy()
    use = test.any(0)
    np.testing.assert_array_equal(use, test.sum(0))
    coefficients = {}
    for i, (a, b) in enumerate(zip(train, test, strict=True)):
        assert not set(names[a]) & set(names[b])
        w = np.array([np.ones(a.sum()), weights(z["frame"].iloc[a]) * a.sum()])
        y = z["y"][a]
        scores = crossfit(z["x"][a], names[a], y, w)
        for policy in range(2):
            l = scores[:, policy]
            beta = calibrate(design(z, a, l), l, y, w[policy])
            for key, v in beta.items():
                coefficients.setdefault(key, np.full((len(train), 2, len(v)), np.nan))[i, policy] = v
        if i % 12 == 0:
            print(s, i, time.perf_counter() - start, flush=True)
    assert all(np.isfinite(f).all() for f in coefficients.values())
    np.savez(path(s), r=z["r"][use], fold=test[:, use].argmax(0), **coefficients)
    print(s, "elapsed", round(time.perf_counter() - start, 1), flush=True)


def evaluate(z, s, policy, bank):
    r = bank["r"]
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    with np.load(OUT / f"quayearly-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        q = f["phase_full"]
    with np.load(OUT / f"reedearly-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        old = f["slope20"]
    p = q @ WIN
    log = odds(p)
    flow = q @ LINK
    cond = q[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
    test = design(z, ix, log)
    short = z["low"][ix] <= 2
    prior = expit(log + 0.2 * log * short)
    np.testing.assert_allclose(old @ WIN, np.clip(prior, flow[:, 3], 1 - flow[:, 2]), atol=2e-7)
    i = int(policy == "review")
    a = bank["fold"]
    ma = {k: k for k in ("short", "level", "cell", "smooth", "race", "strength", "global_slope")}
    ma.update(prior="prior", broad="level", light="level", choose="threshold")
    mc = {k: k for k in ma}
    mc.update(prior="strength")
    effect = {k: np.einsum("ij,ij->i", test[m], bank[mc[k]][a, i]) for k, m in ma.items()}
    effect["opposite"] = np.einsum("ij,ij->i", test["level"], bank["level"][a, 1 - i])
    effect["reverse"] = np.einsum("ij,ij->i", test["level"][:, ::-1], bank["level"][a, i])
    effect["relative"] = effect["level"] - effect["global_slope"]
    effect["contrast"] = effect["level"] - log * bank["level"][a, i, -1]
    effect["hybrid"] = 0.5 * (effect["level"] + effect["race"])
    low = z["low"][ix]
    delta = bank["level"][a, i]
    global_slope = bank["global_slope"][a, i, 0]
    edge, left, right = bank["step"][a, i].T
    left2, right2 = bank["step2"][a, i].T
    effect["step"] = (low <= edge) * (left - right) * log
    effect["ratio"] = effect["step"] / (1 + right).clip(0.25)
    effect["step3"] = (low <= 3) * (bank["step3"][a, i, 0] - bank["step3"][a, i, 1]) * log
    effect["step2"] = short * (left2 - right2) * log
    effect["common"] = short * (bank["short"][a, i, 0] - global_slope) * log
    effect["positive"] = np.maximum(delta[np.arange(len(a)), low - 1] - global_slope, 0) * log
    jump = 1 + (delta[:, :-1] - delta[:, 1:]).argmax(1)
    effect["jump"] = (low <= jump) * effect["relative"] / (1 + global_slope).clip(0.25)
    effect["wrong_step"] = (low > edge) * (left - right) * log
    effect["partial"] = 0.5 * (effect["strength"] - effect["race"])
    effect["stale_partial"] = 0.5 * (effect["prior"] - effect["race"])
    for k in ["inverse", "pair", "linear", "shape", "order"]:
        effect[k] = np.einsum("ij,ij->i", test[k][:, 1:], bank[k][a, i, 1:])
    pred = {"quay": p, "slope20": np.where(short, old @ WIN, p)}
    output = {}
    for k, v in effect.items():
        chance = expit(log + v)
        if k in {
            "short",
            "level",
            "smooth",
            "race",
            "strength",
            "choose",
            "relative",
            "contrast",
            "hybrid",
            "step",
            "ratio",
            "step2",
            "common",
            "jump",
            "partial",
            "inverse",
            "pair",
            "order",
            "shape",
        }:
            law = joint(flow, cond, chance)
            law[v == 0] = q[v == 0]
            output[k] = law
            pred[k] = law @ WIN
        else:
            pred[k] = np.where(v == 0, p, np.clip(chance, flow[:, 3], 1 - flow[:, 2]))
    np.savez(OUT / f"shoalearly-{s}-{policy}-local.npz", r=r, **output)
    assert all(np.isfinite(v).all() for v in pred.values())
    return pred


def report():
    z = setup()
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            bank = dict(f)
        r = bank["r"]
        ix = np.searchsorted(z["r"], r)
        frame = z["frame"].iloc[ix].reset_index(drop=True)
        sec = frame.seconds.to_numpy()
        y = frame.win.to_numpy(int)
        level = z["low"][ix]
        for i, policy in enumerate(("clock", "review")):
            pred = evaluate(z, split, policy, bank)
            scope = dict(
                all=r >= 0, short=level <= 2, large=level >= 3, first=sec == 10, early=sec <= 30, late=sec > 30
            )
            scope.update({"min" + str(m): level == m for m in range(1, 6)})
            for tag, sel in scope.items():
                sub = frame.iloc[sel]
                w = weights(sub) if policy == "review" else np.ones(len(sub)) / len(sub)
                candidates = (
                    list(pred)
                    if tag == "all"
                    else [
                        "slope20",
                        "level",
                        "short",
                        "choose",
                        "smooth",
                        "race",
                        "strength",
                        "relative",
                        "step",
                        "ratio",
                        "common",
                        "step2",
                        "jump",
                        "inverse",
                        "order",
                    ]
                )
                pairs = [("quay", k) for k in candidates if k != "quay"] + [
                    ("slope20", k) for k in candidates if k not in ("quay", "slope20")
                ]
                pairs += [("level", k) for k in ("short", "race", "smooth", "strength")] + [("prior", "strength")]
                if tag == "all":
                    pairs += [
                        ("reverse", "level"),
                        ("opposite", "level"),
                        ("global_slope", "level"),
                        ("wrong_step", "step"),
                        ("stale_partial", "partial"),
                        ("linear", "inverse"),
                        ("pair", "inverse"),
                        ("step2", "inverse"),
                        ("step2", "step"),
                        ("step3", "step"),
                    ]
                losses = {k: np.square(v[sel] - y[sel]) for k, v in pred.items()}
                slope = bank["level"][bank["fold"][sel], i, level[sel] - 1]
                threshold = bank["step"][bank["fold"][sel], i, 0]
                base = np.column_stack([losses[a] for a, b in pairs])
                new = np.column_stack([losses[b] for a, b in pairs])
                stats = intervals(sub, w, base - new)
                stats.update(base=w @ base, score=w @ new, gain=w @ (base - new))
                if tag == "all":
                    ci = intervals(sub.assign(series=sub.event), w, base - new)
                    stats.update(event_low=ci["series_low"], event_high=ci["series_high"])
                fav = pred["quay"][sel] > 0.5
                truth = w @ (fav == y[sel])
                coef = w @ slope + 1
                cut = w @ threshold
                step = bank["step"][bank["fold"][sel], i]
                amount = w @ ((level[sel] <= threshold) * (step[:, 1] - step[:, 2]))
                for j, (a, b) in enumerate(pairs):
                    p = pred[a][sel]
                    q = pred[b][sel]
                    rows.append(
                        dict(
                            split=split,
                            policy=policy,
                            scope=tag,
                            ref=a,
                            model=b,
                            n=len(sub),
                            **{k: v[j] for k, v in stats.items()},
                            before=w @ p,
                            after=w @ q,
                            observed=w @ y[sel],
                            favored=w @ np.where(fav, q, 1 - q),
                            correct=truth,
                            level_slope=coef,
                            chosen_threshold=cut,
                            step_shift=amount,
                            step2_premium=w
                            @ (bank["step2"][bank["fold"][sel], i, 0] - bank["step2"][bank["fold"][sel], i, 1]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shoalearly.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and ref=='quay' and model=='step'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split or not args.score:
        z = setup()
        if args.split:
            fit(z, args.split)
            return
        for split in SPLITS:
            fit(z, split)
    report()


if __name__ == "__main__":
    main()
