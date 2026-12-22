"""Chrysoberyl. Does forecasting first damage and its reversal help name the killer?

Fixed primary. Compare direct and first-HP conditioned direction estimates
at identical Cassiterite Peek occurrence and pair probabilities. Score
strict all-pause summed Brier over 50 directed links plus no event. Require
no gunshot or opposing positive HP in the next 127 ticks and a unique
first opposing firearm kill through tick 320. Ties and earlier action are
negatives. The HP direction is the first gun damage within a hypothetical
pair after the pause, not necessarily the first global damage. Use only
development preplant clocks with two alive on each side, a nearby opponent
pair and a quiet previous second. No future role is an input to a forecast.

The two models train on all unique first-kill pairs within 320 ticks on
the training pauses, also including earlier action. Drop ties or missing
first pairwise HP for these fits only. Direct learns killer side. Chain
learns first HP direction and the probability that the first hitter wins,
using signed features oriented to each hypothetical first hitter and the
same unsigned context. Integrate both possibilities. Test all held pairs
regardless of survival, firing order or later contact. Prior is Cassiterite
Direct trained on all unique first kills. For reversal diagnostics Direct
learns reversal given each potential killer. Both use the training rate of
unambiguous damage to price the reversal endpoint. First-hit diagnostics
are restricted to observed unambiguous pairs.

Odd inputs are T minus CT. Use posture, movement, exposure, team and
resource differences, Cassiterite smoke-aware probes and other pressure.
Even inputs describe shared contest geometry, loadout, health and range.
Basic removes the added weapon, protection, low-health and recent-shot
block while keeping gross gear, HP and readiness. Rotate and Wrong_resource
cycle this block across live teammates. Wrong_opening cycles only signed
probe contrasts. Wrong cycles predicted first-hit odds, Flip reverses them,
Wrong_reply cycles conversion odds. Constant uses a single training rate.
Split factors conversion through instant death on the first damage tick
or later conversion. Pool learns first-hit odds on all damaged training
pairs with a unique first hit, regardless of subsequent kills.

Held is a positive net in opposing gun kills by the opening side from the
kill through 192 more ticks or round end. Trade requires the killer's gun
death to the other side within 128 ticks. Forecast these jointly with the
killer through a common conditional head for each possible killer. History
adds an indicator for reversal, marginalizing over both possibilities.
Given_pair and Given_first score the pause features using the observed
pair, or the pair and damage direction, retrospectively. Given_late_pair
excludes instant kills. The prespecified primary is All, kill, Direct vs
Chain. All other analyses exploratory. Score improvements are Brier
reductions summed over classes including none. Intervals are paired
10,000-draw whole-series bootstraps at fixed forecasts. Strict excludes
overlap of teams, event and map. Teams allows shared maps and Maps omits
the held map only. Overlapping development panels, no independent evidence.

Observed describes a pair with exactly one member in a given category.
Starts and Events count that player's first hits and first kills. Reversed
and Lost count wins from behind and leads lost. First and Prob are means
of the first-hit and direct kill-side forecasts. Weapons are held at the
pause and may change. Misc includes pistols and residual weapon types.
First_wound avoids requiring a kill. Start from all unique first global
opposing gun hits by 320 following the same quiet period. Count same-pair
kills through 128 ticks later or neither. Peer assigns the category from
other live allies. Ready80 requires two ready players with HP >=80. Margin
in both tables is reversals gained minus lost per opportunity. In Counts
the Starts column counts first pairwise HP at the global first HP tick.
Alerts use the earliest qualifying pause per round, action and time are
median seconds to first action and kill on correct calls. Replay examples
are selected after scoring and do not establish causal effects.
"""

import numpy as np
import pandas as pd
from cassiteritecue16 import (
    C,
    T,
    data,
    design,
    features,
    first,
    labels,
    plans,
    probes,
    rank,
    role_map,
    routes,
    sample,
    targets,
    timing,
)
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from scheelitecue16 import shift
from scipy.special import expit
from tidetail16 import intervals


def actions(z, y):
    n = len(z["r"])
    pair, broad, truth = targets(z, y)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    events = raw[
        (raw[:, 2] >= 0) & (raw[:, 3] >= 0) & (raw[:, 2] // 5 != raw[:, 3] // 5) & (raw[:, 4] == 1) & (raw[:, 5] < 2)
    ]
    rows = z["r"]
    lo, hi = np.searchsorted(events[:, 0], [rows, rows + 1])
    count = hi - lo
    index = np.repeat(np.arange(n), count)
    zrow = np.arange(len(index)) + (lo + count - count.cumsum())[index]
    lag = events[zrow, 1] - z["tick"][index]
    take = (lag > 0) & (lag <= 512)
    r = index[take]
    dt = lag[take]
    i, j, _, kind, hp = events[zrow[take], 2:].T
    e = np.where(i < 5, i * 5 + j - 5, j * 5 + i - 5)
    damage = np.full((n, 25, 2), 999)
    wound = (kind == 0) & (hp > 0) & (dt <= 320)
    np.minimum.at(damage, (r[wound], e[wound], i[wound] // 5), dt[wound])
    killed = np.full((n, 25, 2), 999)
    death = kind == 1
    np.minimum.at(killed, (r[death], e[death], i[death] // 5), dt[death])
    first = damage[np.arange(n), pair]
    hurt = first.min(1)
    tfirst = first[:, 0] < first[:, 1]
    tk = z["killer"] < 5
    clear = broad & (first[:, 0] != first[:, 1]) & (hurt <= z["when"])
    switch = clear & (tk != tfirst)
    death = (kind == 1) & broad[r] & (dt >= z["when"][r])
    same = i // 5 == z["killer"][r] // 5
    period = death & (dt <= z["when"][r] + 192)
    plus = np.bincount(r[period & same], minlength=n)
    minus = np.bincount(r[period & ~same], minlength=n)
    trade = death & (dt > z["when"][r]) & (dt <= z["when"][r] + 128) & (j == z["killer"][r])
    traded = np.bincount(r[trade], minlength=n) > 0
    held = broad & (plus > minus)
    global_hit = hurt == damage.min((1, 2))
    np.testing.assert_array_equal(y["kill"] & held, y["held"])
    np.testing.assert_array_equal(y["kill"] & traded, y["trade"])
    labels = dict(
        all_hits=damage,
        all_deaths=killed,
        pair=pair,
        observed=broad,
        clear=clear,
        when=hurt,
        tfirst=tfirst,
        tk=tk,
        reverse=switch,
        held=held,
        traded=traded,
        instant=clear & (z["when"] == hurt),
        global_first=global_hit & clear,
    )
    return labels, truth


def setup():
    z, f = sample()
    y = labels(z)
    forms, x, _ = design(z, f)
    extra = routes(z, f)
    common = data(z, f, extra)[1]["passage"]
    a, truth = actions(z, y)
    stats = probes(z)
    blocks, times, direction = features(z, f, stats, extra["corridor"][1])
    sign, shared = context(z, f, stats, direction)
    return z, y, a, truth, x, forms["lanes"], common, blocks["peek"], times["peek"], sign, shared, direction["direct"]


def context(z, f, stats, direction):
    # Keep T minus CT strength separate from the shared contest.
    # Sign flips whenever the hypothesized first attacker changes.
    s = f["state"][:, :25]
    with np.load(OUT / "costhurt-local.npz") as found:
        rows = np.searchsorted(found["r"], z["absolute"])
        np.testing.assert_array_equal(found["r"][rows], z["absolute"])
        armor = found["armor"][rows] > 0
        helmet = found["helmet"][rows]
    spare = np.load(OUT / "readystate-local.npy", mmap_mode="r")[z["absolute"], -1, :, 1]
    z["helmet"] = helmet
    available = z["available"]
    direct = s[..., 0]

    def pack(*xs):
        return np.stack(xs, axis=2).astype("f") * available[:, :, None]

    fam = z["family"]

    def resources(i, j):
        hp = z["snap"][:, i, 5] / 100
        gun = fam[:, i]
        return pack(
            hp < 0.35,
            hp < 0.2,
            armor[:, i],
            helmet[:, i],
            *[gun == k for k in range(1, 9)],
            z["ready"][:, i] & (spare[:, i] < 5),
            z["recent"][:, i],
            (gun == 1) * (1 - direct),
            (gun >= 6) * direct,
            (gun == 4) & ~helmet[:, j],
            (gun >= 6) & ~armor[:, j],
        )

    t, c = resources(T, C), resources(C, T)
    alive = z["live"].reshape(-1, 2, 5)
    strength = alive.sum(2).astype("f")
    delta = np.broadcast_to((strength[:, 0] - strength[:, 1])[:, None], direct.shape)
    total = np.broadcast_to(strength.sum(1)[:, None], direct.shape)
    flank = np.exp(-z["route"] / 650)

    def nearby(i):
        j = 5 * (i >= 5)[:, None] + np.arange(5)
        ok = (i[:, None] != j) & z["live"][:, j]
        close = flank[:, i[:, None], j] * ok
        return close.max(2), (close * z["ready"][:, j]).max(2)

    ta, tg = nearby(T)
    ca, cg = nearby(C)
    tm = stats[:, T, C - 5, 10]
    cm = stats[:, C, T, 10]
    path = np.exp(-(z["direct"] + z["detour"]) / 800)
    assert direction["extended"].shape[2] == 23 and t.shape[2] == 18
    sign = np.concatenate([direction["extended"], pack(delta, ta - ca, tg - cg), t - c], axis=2)
    symmetric = pack(
        total,
        ta + ca,
        tg + cg,
        direct,
        path,
        z["opening"],
        tm + cm,
        s[..., 2] + s[..., 3],
        s[..., 4],
        s[..., 9] + s[..., 10],
        s[..., 13],
        s[..., 15],
        s[..., 16] + s[..., 17],
        s[..., 18] + s[..., 19],
        s[..., 20] + s[..., 21],
        s[..., 22] + s[..., 23],
        s[..., 24] + s[..., 25],
        t[..., 4] + c[..., 4],
        (fam[:, T] >= 6).astype("f") + (fam[:, C] >= 6),
        armor[:, T] * helmet[:, T] + 1.0 * (armor[:, C] * helmet[:, C]),
    )
    return sign, symmetric


def branch_models(z, a, odd, even, lanes, direct, cv):
    n = len(a["pair"])
    full = a["all_hits"]
    indices, link = np.where(full[:, :, 0] != full[:, :, 1])
    assert z["available"][indices, link].all()
    train_entry = full[indices, link, 0] < full[indices, link, 1]
    wrong = shift(z["live"][:, :5])[:, T] * 5 + shift(z["live"][:, 5:])[:, C - 5]
    pred = {}

    def fold(train, test):
        fit = train & a["clear"]
        i = np.flatnonzero(fit)
        j = a["pair"][i]
        tk = a["tk"][fit]
        first_t = a["tfirst"][fit]
        winner = np.where(tk, 1.0, -1.0)
        starter = np.where(first_t, 1.0, -1.0)
        instant = a["instant"][fit]
        kept = ~a["reverse"][fit]
        diff = odd[i, j]
        situation = even[i, j]
        strength = odd[test]
        context = even[test]

        # For ordinary fits, use T-minus-CT and the shared context.
        # For response fits, express advantages relative to the named side.
        def estimate(outcome, orientation=None, subset=None, mode="all", history=False):
            if mode == "all":
                s, d = diff, situation
                tr = np.arange(len(i)) if subset is None else np.flatnonzero(subset)
                y = outcome[tr]
                s, d = s[tr], d[tr]
            else:
                tr = train[indices]
                y = train_entry[tr]
                s = odd[indices[tr], link[tr]]
                d = even[indices[tr], link[tr]]
            if orientation is not None:
                actor = orientation[tr, None]
                s = np.c_[actor, s * actor]
            x = np.c_[d, s]
            if history:
                x = np.c_[x, 1 - kept.astype(float)]
            mean = x.mean(0)
            sd = x.std(0).clip(min=0.075)
            beta = logistic(np.c_[np.ones(len(y)), (x - mean) / sd], y, penalty=200.0)
            coef = beta[1:] / sd
            k = d.shape[1]
            base = beta[0] - mean @ coef + context @ coef[:k]
            if orientation is None:
                return expit(base + strength @ coef[k:])
            if history:
                adjust = coef[k] + strength @ coef[k + 1 : -1]
                return (
                    expit(base + adjust),
                    expit(base + adjust + coef[-1]),
                    expit(base - adjust),
                    expit(base - adjust + coef[-1]),
                )
            adjust = coef[k] + strength @ coef[k + 1 :]
            return expit(base + adjust), expit(base - adjust)

        def write(tag, p):
            if tag not in pred:
                pred[tag] = np.full((n, 25), np.nan)
            pred[tag][test] = p

        write("win", estimate(tk))
        write("hit", estimate(first_t))
        write("pool", estimate(None, mode="pool"))
        for tag, outcome, sign, subset in [
            ("keep", kept, starter, None),
            ("instant", instant, starter, None),
            ("after", kept, starter, ~instant),
            ("held", a["held"][fit], winner, None),
            ("trade", a["traded"][fit], winner, None),
            ("reverse", ~kept, winner, None),
        ]:
            p, r = estimate(outcome, sign, subset)
            write(tag + "_t", p)
            write(tag + "_c", r)
        write("average", kept.mean())
        write("clear", fit.sum() / (train & a["observed"]).sum())
        # Controlled ablations after the primary. The final 18 signed
        # features are weapon/health status and matchup effects, with
        # three corresponding pooled entries at the end. Retain HP,
        # gear value and readiness from Cassiterite in the control.
        for label, idx in [("resource", np.s_[26:]), ("opening", np.s_[11:23])]:
            s_prev, d_prev = diff, situation
            x_prev, y_prev = strength, context
            diff = diff.copy()
            strength = strength.copy()
            diff[:, idx] = odd[i, wrong[i, j], idx]
            strength[:, :, idx] = odd[np.where(test)[0][:, None], wrong[test], idx]
            if label == "resource":
                situation = situation.copy()
                context = context.copy()
                situation[:, -3:] = even[i, wrong[i, j], -3:]
                context[:, :, -3:] = even[np.where(test)[0][:, None], wrong[test], -3:]
            write("wrong_" + label, estimate(tk))
            if label == "resource":
                write("wrong_hp", estimate(first_t))
                pp, rr = estimate(kept, starter)
                write("wrong_keep_t", pp)
                write("wrong_keep_c", rr)
                diff = diff[:, :26]
                strength = strength[:, :, :26]
                situation = situation[:, :-3]
                context = context[:, :, :-3]
                write("basic", estimate(tk))
                write("basic_hp", estimate(first_t))
                pp, rr = estimate(kept, starter)
                write("basic_keep_t", pp)
                write("basic_keep_c", rr)
            diff, situation = s_prev, d_prev
            strength, context = x_prev, y_prev
        for k, p in enumerate(estimate(a["held"][fit], winner, history=True)):
            write(f"hold{k}", p)
        # Reproduce Cassiterite's direct orientation logit, which uses
        # every unique training kill, including ambiguous first hits.
        use = train & a["observed"]
        k = a["pair"][use]
        actor = lanes[use]
        row = np.arange(len(k))
        x = actor[row, T[k]] - actor[row, C[k]]
        width = x.shape[1]
        inputs = np.c_[x, direct[use, k]]
        sd = inputs.std(0).clip(min=0.07)
        beta = logistic(np.c_[np.ones(len(k)), inputs / sd], a["tk"][use], penalty=180.0)
        coef = beta[1:] / sd
        power = lanes[test] @ coef[:width]
        write("prior", expit(beta[0] + power[:, T] - power[:, C] + direct[test] @ coef[width:]))

    for train, test in cv:
        fold(train, test)
    assert all(np.isfinite(v).all() for v in pred.values())
    return pred


def paths(z, p):
    # Columns give T killer converts first HP, T killer wins from behind,
    # CT killer converts first HP, CT killer wins from behind.
    def from_hp(hit, t, c):
        return np.stack([hit * t, (1 - hit) * (1 - c), (1 - hit) * c, hit * (1 - t)], axis=2)

    def from_kill(t):
        return np.stack(
            [t * (1 - p["reverse_t"]), t * p["reverse_t"], (1 - t) * (1 - p["reverse_c"]), (1 - t) * p["reverse_c"]],
            axis=2,
        )

    t, c = p["keep_t"], p["keep_c"]
    i, j = p["instant_t"], p["instant_c"]
    by = i + (1 - i) * p["after_t"]
    against = j + (1 - j) * p["after_c"]
    h = p["hit"]
    peer = shift(z["live"][:, :5])[:, T] * 5 + shift(z["live"][:, 5:])[:, C - 5]
    row = np.arange(len(h))[:, None]
    forms = dict(
        prior=from_kill(p["prior"]),
        direct=from_kill(p["win"]),
        basic=from_kill(p["basic"]),
        wrong_resource=from_kill(p["wrong_resource"]),
        wrong_opening=from_kill(p["wrong_opening"]),
        chain=from_hp(h, t, c),
        split=from_hp(h, by, against),
        pool=from_hp(p["pool"], t, c),
        wrong=from_hp(h[row, peer], t, c),
        flip=from_hp(1 - h, t, c),
        constant=from_hp(h, p["average"], p["average"]),
        wrong_reply=from_hp(h, t[row, peer], c[row, peer]),
    )
    for law in forms.values():
        np.testing.assert_allclose(law.sum(2), 1)
    return forms


def scoring(z, y, a, truth, s, p, mass, forms):
    rows = []
    n = len(y["kill"])
    all_ = np.ones(n, bool)
    qualifying = y["kill"] & a["clear"]
    pair = a["pair"]
    idx = np.arange(n)
    tor = a["tk"]

    def compare(scope, label, target, bank, tests, mask=all_):
        count = mask.sum()
        t = target[mask]
        scores = {}
        for key, dist in bank.items():
            pred = dist[mask]
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            d = pred - t
            if pred.ndim == 2:
                assert pred.sum(1).max() <= 1.000001
                loss = (d * d).sum(1) + d.sum(1) ** 2
                correct = t[np.arange(count), pred.argmax(1)].sum()
            else:
                loss = d * d
                correct = np.nan
            scores[key] = loss, correct, pred.sum() / count
        gain = np.column_stack([scores[a][0] - scores[b][0] for a, b in tests])
        ci = intervals(z["frame"].iloc[mask], np.ones(count) / count, gain)
        for j, (baseline, method) in enumerate(tests):
            error, correct, prob = scores[method]
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    target=label,
                    base=baseline,
                    model=method,
                    n=count,
                    events=t.sum(),
                    rate=t.sum() / count,
                    prob=prob,
                    correct=correct,
                    previous=scores[baseline][1],
                    brier=error.mean(),
                    reference=scores[baseline][0].mean(),
                    gain=gain[:, j].mean(),
                    series=ci["series_n"][j],
                    up=ci["series_up"][j],
                    low=ci["series_low"][j],
                    high=ci["series_high"][j],
                    leave=ci["series_omit_min"][j],
                )
            )

    def observed(v):
        return v[idx, pair]

    def given(v, side):
        return np.where(side, observed(v[0]), observed(v[1]))

    tests = [
        ("direct", "chain"),
        ("prior", "direct"),
        ("prior", "chain"),
        ("chain", "split"),
        ("chain", "pool"),
        ("wrong", "chain"),
        ("flip", "chain"),
        ("constant", "chain"),
        ("wrong_reply", "chain"),
        ("basic", "direct"),
        ("wrong_resource", "direct"),
        ("wrong_opening", "direct"),
    ]
    kill = {k: v[:, :, :2].sum(2) for k, v in forms.items()}
    diagnostic = {k: observed(v) for k, v in kill.items()}
    compare("given_pair", "t_kill", tor, diagnostic, tests, y["kill"])
    powers = [("basic", "full"), ("rotate", "full")]
    first_prob = dict(
        full=observed(p["hit"]), rotate=observed(p["wrong_hp"]), basic=observed(p["basic_hp"]), pool=observed(p["pool"])
    )
    first = a["tfirst"]
    compare("given_pair", "t_hp", first, first_prob, powers + [("pool", "full")], qualifying)
    convert = {
        k: given((p[t + "keep_t"], p[t + "keep_c"]), first)
        for k, t in [("full", ""), ("rotate", "wrong_"), ("basic", "basic_")]
    }
    convert["constant"] = observed(p["average"])
    convert["split"] = given([p["instant_" + u] + (1 - p["instant_" + u]) * p["after_" + u] for u in ["t", "c"]], first)
    compare(
        "given_first",
        "conversion",
        ~a["reverse"],
        convert,
        powers + [("constant", "full"), ("full", "split")],
        qualifying,
    )
    risk = {k: observed(v[:, :, 1] + v[:, :, 3]) for k, v in forms.items()}
    small = [
        ("direct", "chain"),
        ("prior", "chain"),
        ("chain", "split"),
        ("wrong_reply", "chain"),
        ("constant", "chain"),
    ]
    compare("given_pair", "reversal", a["reverse"], risk, small, qualifying)
    compare(
        "given_late_pair",
        "t_kill",
        tor,
        diagnostic,
        [("direct", "chain"), ("basic", "direct")],
        qualifying & ~a["instant"],
    )
    for tag, flag in [
        ("kill", y["kill"]),
        ("held", y["held"]),
        ("trade", y["trade"]),
        ("reverse", y["kill"] & a["reverse"]),
    ]:
        actual = role_map(truth * flag[:, None], tor[:, None])
        expected = {}
        for key, law in forms.items():
            t = kill[key]
            c = 1 - t
            if tag in ("held", "trade"):
                base = "trade" if tag == "trade" else "held"
                t = t * p[base + "_t"]
                c = c * p[base + "_c"]
            if tag == "reverse":
                t = law[:, :, 1] * p["clear"]
                c = law[:, :, 3] * p["clear"]
            expected[key] = np.c_[mass * t, mass * c]
        contrast = tests if tag == "kill" else small
        if tag == "held":
            # Does first-hit direction mediate how likely the killer's
            # side is to hold a net gun-kill advantage at three seconds?
            for key in ["chain", "direct"]:
                k = forms[key]
                t = k[:, :, 0] * p["hold0"] + k[:, :, 1] * p["hold1"]
                c = k[:, :, 2] * p["hold2"] + k[:, :, 3] * p["hold3"]
                expected[key + "_history"] = np.c_[mass * t, mass * c]
            contrast = contrast + [
                ("chain", "chain_history"),
                ("direct", "direct_history"),
                ("direct", "chain_history"),
            ]
        compare("all", tag, actual["duel"], expected, contrast)

        def margins(v):
            return v.reshape(n, 2, 25).sum(2)

        compare("all_side", tag, margins(actual["duel"]), {k: margins(v) for k, v in expected.items()}, contrast)
    return rows


def patterns(z, y, a, p):
    # Ex-post mechanism check. Score the side selected by its loadout,
    # independent of the actual direction, given a pair really met.
    i = T[a["pair"]]
    j = C[a["pair"]]
    idx = np.arange(len(i))
    out = []
    mask = y["kill"] & a["clear"]
    for label, flag in [
        ("awp", z["family"] == 1),
        ("rifle", np.isin(z["family"], [3, 4, 5])),
        ("misc", (z["family"] >= 6)),
        ("low", z["snap"][:, :, 5] < 40),
        ("helmet", z["helmet"]),
        ("ready", z["ready"]),
    ]:
        sa = flag[idx, i].astype(bool)
        sb = flag[idx, j].astype(bool)
        focus = mask & (sa != sb)
        starts = a["tfirst"] == sa
        win = a["tk"] == sa

        def compare(first, final, sa=sa, focus=focus):
            prop = np.where(sa, first, 1 - first)
            odds = np.where(sa, final, 1 - final)
            return prop[focus].mean(), odds[focus].mean()

        for model, first_prob, kill_prob in [("full", p["hit"], p["win"]), ("basic", p["basic_hp"], p["basic"])]:
            onset, final = compare(first_prob[idx, a["pair"]], kill_prob[idx, a["pair"]])
            n = focus.sum()
            diff = (win.astype(float) - starts.astype(float))[focus]
            ci = intervals(z["frame"].iloc[focus], np.ones(n) / n, diff[:, None])
            out.append(
                dict(
                    split="strict",
                    scope="observed",
                    target=label,
                    model=model,
                    n=n,
                    starts=(starts & focus).sum(),
                    events=(win & focus).sum(),
                    reversed=(win & ~starts & focus).sum(),
                    lost=(starts & ~win & focus).sum(),
                    first=onset,
                    prob=final,
                    rate=win[focus].mean(),
                    margin=diff.mean(),
                    low=ci["series_low"][0],
                    high=ci["series_high"][0],
                )
            )
    for label, flag in [
        ("all", y["kill"]),
        ("clear", mask),
        ("instant", mask & a["instant"]),
        ("late", mask & ~a["instant"]),
        ("convert", mask & ~a["reverse"]),
        ("reverse", mask & a["reverse"]),
    ]:
        out.append(
            dict(
                split="strict",
                scope="counts",
                target=label,
                n=flag.sum(),
                starts=(flag & a["global_first"]).sum(),
                held=(flag & a["held"]).sum(),
                trade=(flag & a["traded"]).sum(),
                won=(flag & y["won"]).sum(),
            )
        )
    return out


def first_wounds(z, y, a):
    # Broader denominator without conditioning on a subsequent kill.
    # Take one earliest opposing firearm injury per pause with no tie.
    hit = a["all_hits"].reshape(-1, 50)
    time = hit.min(1)
    good = y["wait"] & (time <= 320) & ((hit == time[:, None]).sum(1) == 1)
    which = hit.argmin(1)
    pair = which // 2
    t_first = which % 2 == 0
    row = np.arange(len(hit))
    tx, cx = T[pair], C[pair]
    kills = a["all_deaths"][row, pair]
    reply = good & (kills.min(1) <= time + 128) & (kills[:, 0] != kills[:, 1])
    t_win = kills[:, 0] < kills[:, 1]
    assert not (kills.min(1)[reply] < time[reply]).any()
    ready = z["ready"]
    high = z["snap"][:, :, 5] >= 80
    limit = (ready & high)[row, tx] & (ready & high)[row, cx]
    gun = z["family"]
    wrong = np.c_[shift(z["live"][:, :5]), 5 + shift(z["live"][:, 5:])]
    result = []
    for label, flag in [("awp", gun == 1), ("helmet", z["helmet"])]:
        for kind, side, risk in [
            ("role", flag, good),
            ("peer", flag[row[:, None], wrong], good),
            ("ready80", flag, good & limit),
        ]:
            t = side[row, tx].astype(bool)
            c = side[row, cx].astype(bool)
            mask = risk & (t != c)
            contact = t_first == t
            win = reply & (t_win == t)
            die = reply & (t_win != t)
            recovery = win & ~contact
            blow = die & contact
            n = mask.sum()
            margin = (recovery.astype(float) - blow)[mask]
            ci = intervals(z["frame"].iloc[mask], np.ones(n) / n, margin[:, None])
            result.append(
                dict(
                    split="strict",
                    scope="first_wound",
                    target=label,
                    model=kind,
                    n=n,
                    starts=contact[mask].sum(),
                    events=win[mask].sum(),
                    loss=die[mask].sum(),
                    neither=n - reply[mask].sum(),
                    reversed=recovery[mask].sum(),
                    lost=blow[mask].sum(),
                    margin=margin.mean(),
                    low=ci["series_low"][0],
                    high=ci["series_high"][0],
                )
            )
    return result


def alerts(z, y, a, p, mass, forms):
    n = len(y["kill"])
    idx = np.arange(n)
    pair = a["pair"]
    outputs = []

    def show(k, tag):
        row = z["frame"].iloc[k]
        e = pair[k]
        t, c = T[e], C[e]
        print(
            tag,
            row["demo"],
            "round",
            row["round"],
            "sec",
            row["seconds"],
            "tick",
            z["tick"][k],
            "r",
            z["absolute"][k],
            slot(t),
            slot(c),
            "pair prob",
            round(float(mass[k, e]), 4),
            "gun",
            z["family"][k, [t, c]],
            "hp",
            z["snap"][k, [t, c], 5],
            "lead",
            z["lead"][k],
            "first",
            slot(t if a["tfirst"][k] else c),
            a["when"][k],
            "death",
            slot(z["killer"][k]),
            z["when"][k],
            "net",
            z["plus"][k],
            z["minus"][k],
            "T won",
            row["win"],
            "P(H=T),P(K=T) direct,chain,keepT,keepC,basic",
            np.round(
                [
                    p["hit"][k, e],
                    p["win"][k, e],
                    forms["chain"][k, e, :2].sum(),
                    p["keep_t"][k, e],
                    p["keep_c"][k, e],
                    p["basic"][k, e],
                ],
                3,
            ),
        )

    for model in ("prior", "direct", "chain", "split"):
        law = forms[model]
        for label, criteria, positive in [
            ("kill", [0.08, 0.1, 0.15], y["kill"]),
            ("held", [0.08, 0.1, 0.15], y["held"]),
            ("reverse", [0.015, 0.025, 0.04], y["kill"] & a["reverse"]),
        ]:
            t = law[:, :, :2].sum(2)
            c = 1 - t
            if label == "held":
                t = t * p["held_t"]
                c = c * p["held_c"]
            if label == "reverse":
                t = law[:, :, 1] * p["clear"]
                c = law[:, :, 3] * p["clear"]
            forecast = np.c_[mass * t, mass * c]
            guess = forecast.argmax(1)
            prob = forecast.max(1)
            correct = positive & (guess % 25 == pair) & ((guess < 25) == a["tk"])
            for cut in criteria:
                use = first(z, prob, cut)
                if not len(use):
                    continue
                hit = np.zeros(n, bool)
                hit[use] = correct[use]
                outputs.append(
                    dict(
                        split="strict",
                        scope="calls",
                        target=label,
                        model=model,
                        threshold=cut,
                        n=len(use),
                        events=hit.sum(),
                        rate=correct[use].mean(),
                        prob=prob[use].mean(),
                        miss=len(use) - hit.sum(),
                        early=int((~y["wait"][use]).sum()),
                        other=int((y["kill"][use] & ~correct[use]).sum()),
                        action=np.median(z["lead"][hit]) / 64 if hit.any() else np.nan,
                        time=np.median(z["when"][hit]) / 64 if hit.any() else np.nan,
                        held=(hit & y["held"]).sum(),
                        trade=(hit & y["trade"]).sum(),
                        won=(hit & y["won"]).sum(),
                    )
                )
                if model == "chain" and label == "reverse" and cut == 0.015:
                    for tag, flag in [
                        ("reversal", hit),
                        ("bad", y["kill"] & a["clear"] & ~correct & (guess % 25 == pair)),
                    ]:
                        subset = use[flag[use]]
                        if len(subset):
                            show(subset[prob[subset].argmax()], tag)
    hi = mass.argmax(1)
    pick = hi == pair
    ht = p["hit"][idx, pair]

    chain = forms["chain"][idx, pair, :2].sum(1)
    choice = idx[
        a["clear"] & y["kill"] & pick & (a["reverse"]) & ((ht > 0.5) == a["tfirst"]) & ((chain > 0.5) == a["tk"])
    ]
    if len(choice):
        show(choice[mass[choice, pair[choice]].argmax()], "switch")
    awp = z["family"][idx, z["killer"]] == 1
    rival = z["family"][idx, z["victim"]] == 1
    for tag, flag in [("awp_recovered", awp & ~rival), ("awp_lost", rival & ~awp)]:
        subset = idx[a["reverse"] & y["kill"] & flag]
        if len(subset):
            show(subset[mass[subset, pair[subset]].argmax()], tag)
    return outputs


def main():
    z, y, a, truth, x, lanes, common, block, clock, odd, even, old = setup()
    rows = []
    for s, cv in plans(z).items():
        q = timing(x, y, {"peek": clock}, cv)[0]["peek"]
        m = rank(z, y, common, {"peek": block}, cv, truth)["peek"]
        mass = q[:, None] * m
        p = branch_models(z, a, odd, even, lanes, old, cv)
        forms = paths(z, p)
        rows += scoring(z, y, a, truth, s, p, mass, forms)
        if s == "strict":
            rows += patterns(z, y, a, p)
            rows += first_wounds(z, y, a)
            rows += alerts(z, y, a, p, mass, forms)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "chrysoberylcue.csv", index=False, float_format="%.10g")
    key = (df.scope == "all") & (df.target == "kill")
    show = (key & ((df.split == "strict") | (df.base == "direct"))) | (
        (df.scope == "given_first") & (df.split == "strict")
    )
    print(
        df.loc[
            show,
            [
                "split",
                "scope",
                "target",
                "base",
                "model",
                "brier",
                "reference",
                "gain",
                "low",
                "high",
                "correct",
                "previous",
            ],
        ]
        .round(8)
        .to_string(index=False)
    )
    mask = (df.scope == "calls") & (df.model == "chain")
    print(
        df.loc[mask, ["target", "threshold", "n", "events", "rate", "prob", "action", "time", "early", "other"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
