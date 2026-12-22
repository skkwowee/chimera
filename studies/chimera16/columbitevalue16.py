"""Columbite. Learn which side is outperforming its five-second forecast.

All experiments are exploratory on Aragonite development pauses two seconds
after injury. Repeated pauses can refer to one exchange. Primary contrast
for reporting is Adapt versus Tantalite Joint on T round Brier. Strict
excludes event, teams and map. Teams omits teams and event. Maps omits map.
First selects one first eligible pause per round within the named subset.
Series bootstrap intervals condition on fitted forecasts and do not cover
model selection or repeated development comparisons.

For each earlier completed round of this demo average signed five-second
loss advantage minus the expectation from Tantalite. A T advantage means
more CT losses, a CT advantage the reverse, and tied counts score zero.
Average within a round before pooling over earlier rounds. Read the state
before updating and add ten neutral pseudo-rounds. Keep the T perspective
even when sides switch. Adapt multiplies that signal by two on Joint's
log odds. This scale was informed by inspecting development residuals.
No current round result updates any forecast from that round. A replay
requires forecasts and event history for preceding rounds. No identity,
future response, player knowledge or causal effect is inferred.

Run was chosen after these comparisons and combines three logit updates.
Up adds four times earlier round-average residuals for T strictly ahead
after five seconds. It uses previous five-second labels only. No round
winner is required. Run_reset drops prior opposing-side blocks. Run_peer
tracks the club across side switches and Run_skip drops the immediately
preceding scored round. Pastwin uses previous round win errors instead.
Focus is based on current C4 and T approach for regional checks.

The equipment update adds half the change from Count to Combined in log
odds. Fit both using training loss counts and the same Wide features.
Average over all 36 held count possibilities. Compare the Count estimate
to Tantalite's recorded value. Joint already accounts for individual
losses, so add only the change. Combined adds sparse roster, equipment,
proximity, reserves and health interactions. Move cycles kits among living
allies. Combat uses a separate recursion over surviving counts, discounting
outnumbered sides by a count exponent of .6 and giving mean strength an
exponent of 1.5. Field adds this recursion to Combined. Add models transfer
a full change to Joint. Mix models also apply Adapt. Direct removes future
branches from Field.

Nudge uses the most recent pause one to five seconds earlier in the round.
If counts changed, truncate its loss count forecast to cases allowing at
least the observed losses, and subtract the realized advantage so far.
Increase current log odds by .4 times the new minus old residual mean
advantage clipped at one. These forecasts end at different horizons.
If no one died, move one quarter toward the old log odds with the gap
clipped at one. Run_now omits Nudge. Run_none omits Up. Tilt instead
reweights count probabilities exponentially by historical advantage,
preserving support. None of these adjustments uses the current winner
or unrealized outcomes. Prior odds were inspected in development while
selecting methods and weights. Three cutoffs audit prefix invariance
by changing labels from that round onward. Shift alerts retain one first
crossing per round oriented toward the team whose probability increased.
"""

import time

import numpy as np
import pandas as pd
from reefgrid16 import read as roster
from scipy.special import logit
from smithsonitevalue16 import assess, gather, rotate
from tantaliteprice16 import (
    BITS,
    COUNTS,
    IDS,
    OUT,
    context,
    development,
    expit,
    gap,
    groups,
    labels,
    logistic,
    sample,
    side,
    standard,
    values,
)
from tantaliteset16 import FILE as SET

FILE = OUT / "columbitevalue.csv"
DELTA = COUNTS % 6 - COUNTS // 6
ADV = np.sign(DELTA)


def ledger(z, frame, p, idx, order):
    """Update from earlier rounds only. All current reads share the forecast state."""
    r = z["r"]
    y = z["win"]
    wins = p[:, 71]
    raw = p[:, :36]
    death = BITS[idx]
    small = z["x"][:, 0, :, 7] < 3000
    risk = p[:, 36:46]
    miss = risk - death
    sign = ADV[IDS[idx]] - raw @ ADV
    delta = DELTA[IDS[idx]] - raw @ DELTA
    np.testing.assert_allclose(delta, gap(side(miss)), atol=4e-6)
    # Smooth response in each direction, raw score and forecast-error controls.
    seq = np.c_[
        sign,
        delta,
        gap(side(miss * small)),
        gap(side(miss * ~small)),
        y - wins,
        2.0 * y - 1,
        ADV[IDS[idx]],
        (ADV[IDS[idx]] == 1) - raw @ (ADV == 1),
        raw @ (ADV == -1) - (ADV[IDS[idx]] == -1),
    ]
    up = np.where(order[r, 0] < 5, 1, -1)
    rd = frame["round"].to_numpy()
    group = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    n = len(frame)
    prev = np.zeros_like(seq)
    masks = {
        name: np.zeros(n) for name in ("club", "reset", "skip", "first", "opening", "old", "recent", "all", "double")
    }
    periods = np.zeros(n, int)
    for code in np.unique(group):
        ix = np.flatnonzero(group == code)
        past = []
        accum = np.zeros(seq.shape[1])
        for h in np.unique(rd[ix]):
            rows = ix[rd[ix] == h]
            who = up[rows[0]]
            assert len(np.unique(r[rows])) == 1 and (up[rows] == who).all()
            count = len(past)
            periods[rows] = count
            prev[rows] = accum / (10 + count)
            if count:
                prev_round, team, avg, start, size = np.array(past).T
                assert prev_round.max() < h
                np.testing.assert_allclose(prev[rows[0], 0], avg.sum() / (10 + count), atol=1.0e-7)
                same = who == team
                opening = prev_round <= 12
                recent = prev_round >= h - 4

                def rate(v, base=10):
                    return v.sum() / (base + len(v))

                masks["club"][rows] = rate(avg * who * team)
                masks["reset"][rows] = rate(avg[same])
                masks["skip"][rows] = rate(avg[prev_round < h - 1])
                masks["first"][rows] = rate(start)
                masks["opening"][rows] = rate(avg[opening])
                masks["old"][rows] = rate(avg[~same])
                masks["recent"][rows] = rate(avg[recent])
                masks["all"][rows] = (avg @ size) / (70 + size.sum())
                masks["double"][rows] = rate(avg, 20)
            # Commit observations only once the simulated round has ended.
            complete = seq[rows].mean(0)
            past.append((h, who, complete[0], sign[rows[0]], len(rows)))
            accum += complete
    assert not prev[periods == 0].any()
    return prev, masks, periods


def basis(z, body, danger, key):
    x = z["x"][:, 0]
    kit = z["kit"]
    live = z["live"]
    size = side(live)
    peer = rotate(live)
    if key == "move":
        kit = np.take_along_axis(kit, peer[:, :, None], axis=1)
    hp = x[:, :, 5] / 100
    armour = (x[:, :, 6] > 0) * live
    cheap = (x[:, :, 7] < 2200) * live
    gear = x[:, :, 7].clip(0, 6500) / 5000
    rifle = kit[:, :, 7:10].sum(2) > 0
    awp = kit[:, :, 6] > 0
    gun = rifle | awp
    helm = kit[:, :, 11]
    utility = kit[:, :, 1] + 0.6 * kit[:, :, 2] + 0.7 * kit[:, :, 4:6].sum(2)
    now = 115 - z["sec"]
    short = np.exp(-now / 20)
    power = 0.28 + 0.3 * hp + 0.18 * armour + 0.11 * helm + 0.4 * gun + 0.13 * awp + 0.07 * utility - 0.1 * cheap
    if key == "bare":
        power = 0.4 + 0.6 * hp
    strength = live * power * (1 - 0.3 * danger)
    if key == "pool":
        strength = np.repeat(side(strength) / size, 5, axis=1) * live

    def best(a):
        return (a * live).reshape(-1, 2, 5).max(2)

    def total(a):
        return gap(side(a * live))

    def mean(a):
        return gap(side(a * live) / size)

    near = np.exp(-z["dist"][:, 0] / 725)
    bag = kit[:, :, 0]
    carry = (bag[:, None] * near).sum(2)
    target = expit(2 * gap((near[:, :, :5] * strength[:, None, :5]).sum(2) + 2 * carry))
    reach = target[:, None] * near[:, 0] + (1 - target[:, None]) * near[:, 1]
    guard = side(strength * reach)
    lead = gap(guard)
    even = gap(size) == 0
    few = size.min(1) <= 2
    strongest = gap(best(strength))
    health = gap(best(hp))
    arms = np.c_[
        total(gun),
        mean(gun),
        total(cheap),
        total(helm),
        total(utility),
        total(kit[:, :, 10]),
        total(armour) * mean(cheap) ** 2,
        mean(gear) * few,
    ]
    sparse = np.c_[
        health * even,
        health * few,
        strongest,
        mean(strength),
        gap(size) * few,
        total(strength) * even,
        lead * few,
        lead * short,
    ]
    back = np.c_[
        total(strength * reach),
        gap(best(strength * reach)),
        total(utility * reach),
        total((~gun) * reach),
        gap(side((1 - reach) * strength)),
    ]
    interaction = np.c_[
        gap(size) * mean(gear) ** 2,
        mean(gear) * even,
        mean(gear) * (size.sum(1) / 10),
        total(hp**0.5),
        total(hp < 0.34),
        total(armour * (hp < 0.27)),
        total(utility) * short,
    ]
    return dict(
        arms=arms, sparse=sparse, back=back, interaction=interaction, combined=np.c_[arms, sparse, back, interaction]
    ), strength


def combat(z, strength):
    # All 36 loss-count branches use the same living mean quality. A
    # hypothetical next fight is chosen from the surviving force ratio.
    size = side(z["live"])
    mean = side(strength) / size
    mean = mean.clip(0.30, 1.75)
    chance = np.zeros((len(mean), 6, 6))
    chance[:, 1:, 0] = 1.0
    for i in range(1, 6):
        for j in range(1, 6):
            attack = mean[:, 0] ** 1.5 * i**0.6
            hold = mean[:, 1] ** 1.5 * j**0.6
            chance[:, i, j] = (attack * chance[:, i, j - 1] + hold * chance[:, i - 1, j]) / (attack + hold)
    after = (size[:, None] - np.c_[COUNTS // 6, COUNTS % 6]).clip(0)
    a, b = after.transpose(2, 0, 1)
    value = chance[np.arange(len(z["r"]))[:, None], a, b]
    survivors = a + b
    ratio = (a - b) / (survivors.clip(1))
    reserve = mean[:, 0, None] * a - mean[:, 1, None] * b
    clock = np.exp(-(115 - z["sec"]) / 17)
    return np.stack([logit(value.clip(0.02, 0.98)), reserve, ratio * (survivors <= 4), (a - b) * clock[:, None]], 2)


def designs(z, d):
    x, body, danger = context(z, d)
    count, _ = values(z, body, danger)
    parts, strength = basis(z, body, danger, "main")
    forms = {"count": (None, None), "combat": (None, combat(z, strength))}
    for key, v in parts.items():
        forms[key] = (v, None)
    forms["field"] = (parts["combined"], forms["combat"][1])
    for key in ["move", "bare", "pool"]:
        other, strength = basis(z, body, danger, key)
        forms[key] = (other["combined"], combat(z, strength))
    return x, count, forms, body


def fit(z, x, count, forms, idx, f, cv):
    row = np.arange(len(x))
    real = IDS[idx]
    sample = count[row, real]
    law = f[:, :36]
    y = z["win"]
    result = {k: np.zeros(len(x)) for k in forms}
    result["direct"] = np.zeros(len(x))
    countprice = np.zeros_like(law)
    for tr, te in zip(*cv, strict=True):
        base = standard(x, tr)
        base[:, 26:] *= 0.5
        for k, (extra, branch) in forms.items():
            v = base
            if extra is not None:
                v = np.c_[base, 0.45 * standard(extra, tr)[:, 1:]]
            a = sample[tr]
            q = count[te]
            if branch is not None:
                a = np.c_[a, branch[tr, real[tr]]]
                q = np.concatenate([q, branch[te]], 2)
            h = v.shape[1]
            if k == "field":
                result["direct"][te] = expit(v[te] @ logistic(v[tr], y[tr], penalty=125))
            coef = logistic(np.c_[v[tr], a], y[tr], penalty=125)
            cond = expit((v[te] @ coef[:h])[:, None] + q @ coef[h:])
            result[k][te] = (cond * law[te]).sum(1)
            if k == "count":
                countprice[te] = cond
    np.testing.assert_allclose(result["count"], f[:, 72], atol=1.0e-6, rtol=0)
    return result, countprice


def perturb(p, d):
    return expit(logit(p.clip(1e-7, 1 - 1e-7)) + d)


def tune(z, f, prev, masks, pred, prices):
    p = f[:, 71]
    q = f[:, :36]
    signal = prev[:, 0]
    pooled = {k: perturb(p, 2 * v) for k, v in masks.items()}
    pooled.update(
        joint=p,
        adapt=perturb(p, 2 * signal),
        mild=perturb(p, signal),
        bold=perturb(p, 3 * signal),
        opposite=perturb(p, -2 * signal),
        differential=perturb(p, prev[:, 1]),
        weak=perturb(p, prev[:, 2]),
        strong=perturb(p, prev[:, 3]),
        pastwin=perturb(p, 2 * prev[:, 4]),
        score=perturb(p, prev[:, 5]),
        raw=perturb(p, prev[:, 6]),
        up=perturb(p, 4 * prev[:, 7]),
        down=perturb(p, 4 * prev[:, 8]),
    )
    direction = {"joint": q}
    for name, magnitude in [
        ("tilt", 2 * signal),
        ("low", signal),
        ("high", 3 * signal),
        ("reverse", -2 * signal),
        ("team", 2 * masks["club"]),
    ]:
        v = q * np.exp(magnitude[:, None] * ADV)
        v /= v.sum(1, keepdims=True)
        shift = ((v - q) * prices).sum(1)
        pooled[name] = (p + shift).clip(0, 1)
        direction[name] = v
    for name, a in pred.items():
        pooled[name] = a
        if name not in ("count", "direct"):
            pooled["add_" + name] = perturb(
                p, logit(a.clip(1e-6, 1 - 1e-6)) - logit(pred["count"].clip(1e-6, 1 - 1e-6))
            )
            pooled["mix_" + name] = perturb(pooled["add_" + name], 2 * signal)
    return pooled, direction


def report(rows, z, frame, s, idx, pred, book):
    y = z["win"]
    full = np.ones(len(y), bool)
    for label, mask in [("win", full), ("later", frame["round"].to_numpy() > 12)]:
        sub = {
            k: v[mask]
            for k, v in pred.items()
            if label == "win"
            or k
            in ["joint", "adapt", "club", "reset", "pastwin", "tilt", "up", "run", "run_none", "run_peer", "run_now"]
        }
        assess(rows, dict(r=z["r"][mask]), frame.iloc[np.flatnonzero(mask)], s, label, y[mask], sub, ["adapt", "run"])
        names = [
            "joint",
            "adapt",
            "tilt",
            "field",
            "direct",
            "count",
            "add_field",
            "mix_field",
            "add_combat",
            "mix_combat",
            "pastwin",
            "club",
            "up",
            "nudge",
            "run",
            "run_none",
            "unchanged",
        ]
        print(
            s,
            label,
            {k: round(float(((v - y[mask]) ** 2).mean()), 7) for k, v in sub.items() if k in names},
            flush=True,
        )
    matrix = np.eye(3)[ADV + 1]
    assess(rows, z, frame, s, "advantage", matrix[IDS[idx]], {k: v @ matrix for k, v in book.items()}, ["tilt"])


def lanes(z, frame, f, idx, body):
    # Previous rounds' excess frequency of T wins in the five-second race,
    # and where it happened. Focus is fixed at the current reading.
    rd = frame["round"].to_numpy()
    group = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    x = z["x"][:, 0]
    live = z["live"]
    near = np.exp(-z["dist"][:, 0] / 825)
    press = (near[:, :, :5] * (body[:, :5] + 2 * z["kit"][:, :5, 0])[:, None]).sum(2)
    focus = press.argmax(1)
    poor = (side(x[:, :, 7] * live) / side(live) < 3000).any(1)
    receive = (ADV[IDS[idx]] > 0).astype(float) - f[:, :36] @ (ADV > 0)
    ident = roster()[z["r"]]
    up = np.where(ident[:, 0] < 5, 1, -1)
    result = {
        k: np.zeros(len(f))
        for k in [
            "front",
            "opposite_site",
            "eco",
            "rich",
            "reset_up",
            "old_up",
            "home",
            "skip_up",
            "masked",
            "one",
            "sparse",
            "fast",
            "under",
            "attack",
            "equal",
            "quiet",
            "sum",
        ]
    }
    even = gap(side(live)) == 0
    clear = ~z["seen"].any((1, 2, 3))
    weak = side(x[:, :, 7] * live) / side(live)
    masks = {
        "eco": poor,
        "rich": ~poor,
        "masked": clear,
        "sparse": side(live).min(1) <= 2,
        "fast": z["sec"] < 50,
        "under": gap(weak) < 0,
        "attack": gap(weak) >= 0,
        "equal": even,
        "quiet": ~(z["activity"][:, :, 0] < 32).any(1),
    }
    items = list(masks)
    lab = np.stack([receive * masks[k] for k in items], 1)
    for code in np.unique(group):
        ix = np.flatnonzero(group == code)
        total = 0
        marker = np.zeros(2)
        counter = np.zeros(len(items))
        first = 0
        club = 0
        previous = 0
        for n, h in enumerate(np.unique(rd[ix])):
            rows = ix[rd[ix] == h]
            den = 10 + n
            sign = up[rows[0]]
            result["sum"][rows] = total / den
            result["front"][rows] = marker[focus[rows]] / den
            result["opposite_site"][rows] = marker[1 - focus[rows]] / den
            result["reset_up"][rows] = (total + club * sign) / 2 / den
            result["old_up"][rows] = (total - club * sign) / 2 / den
            result["home"][rows] = sign * club / den
            result["one"][rows] = first / den
            result["skip_up"][rows] = (total - previous) / den
            for k, v in zip(items, counter, strict=True):
                result[k][rows] = v / den
            # The diagnostic state is then advanced to the next round.
            first += receive[rows[0]]
            previous = receive[rows].mean()
            total += previous
            club += sign * previous
            marker += np.bincount(focus[rows], weights=receive[rows], minlength=2) / len(rows)
            counter += lab[rows].mean(0)
    return result


def momentum(z, f, delay):
    """Compare today's casualty distribution with an older surviving-count forecast."""
    r = z["r"]
    clk = r.astype(np.int64) * 10**7 + z["tick"]
    assert (np.diff(clk) > 0).all()
    prior = np.maximum(0, np.searchsorted(clk, clk - delay, side="right") - 1)
    gap_ticks = clk - clk[prior]
    ok = (r[prior] == r) & (gap_ticks <= 320)
    remain = side(z["live"][prior] * 1.0) - side(z["live"] * 1.0)
    assert (remain[ok] >= 0).all()
    advance = -gap(remain)
    q = f[:, :36]
    old = q[prior]
    possible = (remain[:, :1] <= COUNTS // 6) & (remain[:, 1:] <= COUNTS % 6)
    post = old * possible
    total = post.sum(1, keepdims=True)
    post /= total.clip(1e-8)
    still = ok & (remain.sum(1) == 0)
    changed = ok & ~still & (total[:, 0] > 1e-6)
    reversal = q @ DELTA - (post @ DELTA - advance)
    level = logit(f[:, 71].clip(1.0e-5, 1 - 1.0e-5))
    return 0.4 * reversal.clip(-1, 1) * changed + 0.25 * (level[prior] - level).clip(-1, 1) * still


def explain(z, frame, f, idx, prev, result, pred):
    np.testing.assert_allclose(result["sum"], prev[:, 7], atol=1e-8)
    p = f[:, 71]
    for name, v in result.items():
        if name != "sum":
            pred["up_" + name] = perturb(p, 4 * v)
    momentum_now = momentum(z, f, 64)
    pred["nudge"] = perturb(p, momentum_now)
    pred["quick"] = perturb(p, momentum(z, f, 24))
    pred["slow"] = perturb(p, momentum(z, f, 128))
    pred["unchanged"] = perturb(pred["up"], momentum_now)
    for key in ["sparse", "field", "back", "arms"]:
        odds = logit(pred["add_" + key]) - logit(p)
        pred["run_" + key] = perturb(pred["up"], 0.5 * odds + momentum_now)
    pred["run"] = perturb(pred["up"], 0.5 * (logit(pred["add_combined"]) - logit(p)) + momentum_now)
    pred["run_reset"] = perturb(pred["run"], -4 * result["old_up"])
    pred["run_peer"] = perturb(pred["run"], -4 * result["sum"] + 4 * result["home"])
    pred["run_skip"] = perturb(pred["run"], -4 * result["sum"] + 4 * result["skip_up"])
    pred["run_now"] = perturb(pred["run"], -momentum_now)
    pred["run_none"] = perturb(pred["run"], -4 * result["sum"])


def check(z, frame, f, idx, order, body, prev, cache):
    # Perturb current and later outcome labels at three fixed boundaries.
    for cutoff in (3, 12, 18):
        m = frame["round"].to_numpy()
        y = z["win"].copy()
        y[m >= cutoff] = ~y[m >= cutoff]
        branch = idx.copy()
        branch[m >= cutoff] = 0
        z2 = dict(z, win=y)
        a, _, _ = ledger(z2, frame, f, branch, order)
        b = lanes(z2, frame, f, branch, body)
        np.testing.assert_array_equal(a[m <= cutoff], prev[m <= cutoff])
        for key in cache:
            np.testing.assert_array_equal(b[key][m <= cutoff], cache[key][m <= cutoff])


def examples(rows, z, frame, pred, cache, periods):
    old = pred["joint"]
    y = z["win"]
    for key in ("adapt", "up", "run"):
        p = pred[key]
        diff = p - old
        for cut in (0.025, 0.05, 0.075):
            a = np.flatnonzero(abs(diff) >= cut)
            sel = a[np.unique(z["r"][a], return_index=True)[1]]
            if not len(sel):
                continue
            t = diff[sel] > 0
            hit = t == y[sel]
            q = np.where(t, p[sel], 1 - p[sel])
            prior = np.where(t, old[sel], 1 - old[sel])
            rows.append(
                dict(
                    split="strict",
                    scope="shift",
                    task="win",
                    model=key,
                    ref="joint",
                    cut=cut,
                    n=len(sel),
                    rounds=len(np.unique(z["r"])),
                    observed=hit.mean(),
                    forecast=q.mean(),
                    prior=prior.mean(),
                    hits=hit.sum(),
                    miss=(~hit).sum(),
                    gain=np.mean((hit - prior) ** 2 - (hit - q) ** 2),
                )
            )
            if key in ("up", "run") and cut == 0.05:
                for yes in (True, False):
                    ids = sel[hit == yes]
                    if len(ids):
                        i = ids[np.argmax(abs(diff[ids]))]
                        a = frame.iloc[i]
                        print(
                            key,
                            a.pair,
                            a["map"],
                            a["round"],
                            z["tick"][i],
                            old[i],
                            p[i],
                            "win",
                            y[i],
                            "count",
                            side(z["live"])[i],
                            "completed",
                            periods[i],
                            "excess",
                            cache["sum"][i] * (10 + periods[i]),
                            "up",
                            pred["up"][i],
                            flush=True,
                        )


def balanced(rows, z, frame, s, p):
    from tidetail16 import intervals

    _, r, n = np.unique(z["r"], return_inverse=True, return_counts=True)
    w = 1 / n[r]
    q = (p["run"] - z["win"]) ** 2
    for name in ("joint", "up", "adapt", "nudge", "run_none", "run_skip"):
        v = (p[name] - z["win"]) ** 2
        stats = intervals(frame, w, (v - q)[:, None])
        rows.append(
            dict(
                split=s,
                scope="round_weight",
                task="win",
                n=len(n),
                model="run",
                ref=name,
                score=np.average(q, weights=w),
                base=np.average(v, weights=w),
                gain=np.average(v - q, weights=w),
                **{k: h[0] for k, h in stats.items()},
            )
        )
    equal = gap(side(z["live"])) == 0
    blocked = ~z["seen"].any((1, 2, 3))
    for tag, mask in [
        ("early", frame["round"].to_numpy() <= 12),
        ("hidden_even", blocked & equal),
        ("other", ~(blocked & equal)),
    ]:
        subset = {
            k: v[mask]
            for k, v in p.items()
            if k in ("joint", "adapt", "up", "run", "nudge", "run_none", "run_peer", "run_now")
        }
        assess(rows, dict(r=z["r"][mask]), frame.iloc[np.flatnonzero(mask)], s, tag, z["win"][mask], subset, ["run"])


def main():
    start = time.monotonic()
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    order = roster()
    idx, _ = labels(z)
    x, count, forms, body = designs(z, d)
    print("context", round(time.monotonic() - start, 1), flush=True)
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(SET, z, s)["joint"]
        prev, masks, periods = ledger(z, frame, f, idx, order)
        chosen = (
            forms
            if s == "strict"
            else {k: forms[k] for k in ("count", "field", "combat", "sparse", "arms", "combined", "back")}
        )
        pred, prices = fit(z, x, count, chosen, idx, f, cv)
        pooled, direction = tune(z, f, prev, masks, pred, prices)
        cache = lanes(z, frame, f, idx, body)
        explain(z, frame, f, idx, prev, cache, pooled)
        if s == "strict":
            check(z, frame, f, idx, order, body, prev, cache)
            examples(rows, z, frame, pooled, cache, periods)
        report(rows, z, frame, s, idx, pooled, direction)
        balanced(rows, z, frame, s, pooled)
        print(s, round(time.monotonic() - start, 1), flush=True)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
