"""Ebony. Quantify the effect of searching many prior player histories.

Development only, with preplant pauses in 83 demos, 61 series. All player
events from a round enter forecasts only in *later* rounds in that demo.
Reset at halftime and each 3-round OT block. Use equipment at freeze end.
T-win updates add 4p(1-p) times an offset to Sumacblend Average and clip
to pre-existing flow bounds. Positive gain reduces Brier. Clock weights
pauses equally, review balances series, rounds and pauses. The series
intervals condition on forecasts and omit refitting and candidate choice.

Nearest was fixed before scoring this comparison. At each pause, find
the closest living T/CT pair in XYZ, resolving ties in slot order. Use
their T minus CT gun damage / 100 over four earlier rounds, times .04,
divided by 2 plus number of rounds they exchanged any gun damage. Swap
cycles CT identity without rematching, including possibly fallen actors.
Lag shifts the previous rounds back one and team averages all 25 prices.

Full is deliberately exploratory. The eight terms were chosen after
screening 3,564 histories on these same outcomes. Do not infer transfer
from Full, Strong (1.5x), or Fit_full, which refits only the price. Sum
each player's event count over 1, 2 or 4 preceding rounds, divide by 6
plus number of available rounds and use T minus CT. When weighted by
a role, first center each player's history on their own side's mean.
Terms and scales are in components(). Swap rolls role assignment, lag
shifts history one round earlier and old uses non-overlapping history.

Damage means positive HP lost to opponents, in hundreds. Anchor on first
firearm damage to self (own), any ally (mate), first personal firearm
damage dealt (dealt) or first opposing non-firearm damage received
(nongun). Post covers +1..128 ticks, delay +129..256, pre -128..-1.
Reply identifies hitting one's first attacker from that completed round,
even if the attack happened later. Ordered requires it already happened.
Support means a teammate previously hit that target first. Earliest ties
use lower attacking slot. Utility counts non-gun weapon_fire events,
which include other actions. Step messages are emissions, not hearing.
Missing channels count zero. No intent or causal interpretation.

Scan8, Scan32 and Scan128 repeat selection inside each outer training set
using first-pause winner residuals on score, resources and roster controls.
Take the largest absolute signed associations after RMS scaling, requiring
10% nonzero support. Combine signed features clipped at three RMS units
with .04/sqrt(k) weights. Train fits this price via ridge. No upstream
predictions enter either fit. This differs from the exploratory search.

Sign sensitivity repeats a retrospective mechanical search, not Full.
Hold features and predictions fixed, assign one random +/- sign to all
residuals from each series across both policies and reselect every draw.
Rank by absolute sum of the clock and review Brier descent directions,
normalized by clock RMS probability movement. Use the corresponding
sign and size .012 per RMS, capping each offset at +/-.055. Top eight of
99 event statistics x 12 roles including team x 3 horizons. These are
candidate counts, not independent features. Sumac sensitivity uses the
same algorithm with the top five of an approximate search across Sumac
histories against Alderblend Both. It cannot reconstruct the prior manual
choices. Linearized ignores feasibility bounds. Feasible clips updates.
Use 1000 draws to characterize scale. The perturbation does not preserve
binary residual distributions or simulate a new demo. Share_ge is the
fraction matching or exceeding observed gain, not a calibrated p-value.
"""

import numpy as np
import pandas as pd
from alderbuy16 import pooled as alder
from beechstart16 import diff, roster_history, spread, team, total
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from sumacbuy16 import evaluate, events, features


def responses(g):
    e, row, freeze, finish, end, firstkill, _ = g["events"]
    n = len(freeze)
    _, t, i, j, gun, kind, loss = e.T
    opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    hit = (kind == 0) & opp & (loss > 0)
    wound = hit & (gun == 1)
    gunfire = (kind == 2) & (gun == 1) & (i >= 0)
    steps = (kind == 3) & (i >= 0)
    util = (kind == 2) & (gun == 0) & (i >= 0)

    def first(mask, a, b=None):
        v = np.full((n, 10) if b is None else (n, 10, 10), np.inf)
        ix = (row[mask], a[mask])
        if b is not None:
            ix += (b[mask],)
        np.minimum.at(v, ix, t[mask])
        return v

    pair = first(wound, j, i)
    hurt = pair.min(2)
    attacker = pair.argmin(2)
    ally = (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    mate = np.where(ally, hurt[:, None, :], np.inf).min(2)
    hurt2 = np.sort(pair, axis=2)[:, :, 1]
    lost = hurt < np.inf
    area = first(hit & (gun == 0), j)

    def count(mask, a=i, amt=None):
        target = np.zeros((n, 10))
        np.add.at(target, (row[mask], a[mask]), 1 if amt is None else amt[mask])
        return target

    pool = dict(
        multi=hurt2 < np.minimum(hurt + 128, finish[:, None] + 1),
        focus=hurt2 < np.inf,
        burst=lost & (end <= hurt + 32),
        escape=lost & (end > hurt + 128),
        first=lost & (hurt <= mate),
        vulnerable=lost & (hurt > mate) & (hurt <= mate + 128),
        protected=lost & (mate <= hurt + 128) & (mate >= hurt),
        spread=(pair < np.inf).sum(1),
        priority=(pair < np.inf).sum(2),
        profit=count(hit & (gun == 0), i, loss) / 100,
        exposed=count(hit & (gun == 0), j, loss) / 100,
        utility=count(util),
        open_util=count(util & (t < firstkill[row])),
        open_gun=count(gunfire & (t < firstkill[row])),
        pressure=count(wound & (t <= hurt[row, j] + 128) & (attacker[row, j] != i), i, loss) / 100,
    )
    for label, base in dict(own=hurt, mate=mate, nongun=area, dealt=pair.min(1)).items():
        dt = t - base[row, i]
        for name, mask in dict(
            post=(dt > 0) & (dt <= 128), pre=(dt >= -128) & (dt < 0), delay=(dt > 128) & (dt <= 256)
        ).items():
            prefix = label + "_" + name + "_"
            for tag, cond in dict(
                move=steps,
                fire=gunfire,
                utility=util,
                damage=wound,
                reply=wound & (attacker[row, i] == j),
                kill=(kind == 1) & opp,
                support=wound & (hurt[row, j] < t) & (attacker[row, j] != i),
            ).items():
                pool[prefix + tag] = count(
                    mask & cond, i, loss / 100 if tag in ("damage", "reply", "support") else None
                )
    dt = t - mate[row, i]
    known = wound & (attacker[row, i] == j) & (dt > 128) & (dt <= 256) & (hurt[row, i] < t)
    g["ordered"] = count(known, i, loss / 100)
    return pool


def roles(g):
    f = g["freeze"]
    return dict(
        smoke=f[:, :, 7],
        flash=f[:, :, 8],
        he=f[:, :, 9],
        flame=f[:, :, 10] + f[:, :, 11],
        any=f[:, :, 7:12].sum(2),
        up=(g["gear0"] >= 4000) & ~g["survive"],
        premium=g["premium"],
        awp=f[:, :, 12],
        away=~g["survive"],
        gear=g["gear0"] / 5000,
        cash=g["cash"] / 5000,
    )


def bank(g, array, k, delay=0):
    i, j, keep, gap, past, *_ = g["log"]
    mask = keep & (gap > delay) & (gap <= delay + k)
    return past(array, mask) / (6 + np.bincount(i, mask.astype(float), minlength=len(array)))[:, None]


def center(v):
    return v - spread(team(v).mean(2))


def components(g, pool):
    """T minus CT across either a whole team or an equipment-weighted assignment."""
    role = roles(g)

    def delta(tag, k, who="team", lag=0, shift=0):
        v = bank(g, pool[tag], k, lag)
        if who == "team":
            return total(v)
        mat = np.roll(team(role[who]), shift, axis=2).reshape(-1, 10)
        return total(center(v) * mat)

    keys = [
        ("nongun_delay_fire", 2, "gear", 0.22),
        ("mate_delay_reply", 2, "gear", 1.35),
        ("mate_post_support", 2, "team", 0.25),
        ("mate_delay_move", 4, "team", 0.012),
        ("nongun_delay_damage", 2, "team", -0.27),
        ("utility", 2, "smoke", -0.06),
        ("dealt_post_kill", 2, "premium", 0.25),
        ("mate_post_support", 4, "he", -0.55),
    ]

    def make(shift=0, lag=0, time="", mode="", cap=0.055):
        cols = []
        for tag, k, who, rate in keys:
            if mode == "last":
                k = 1
            if mode == "wide":
                k = 4
            if time == "reverse":
                tag = tag.replace("_delay_", "_pre_").replace("_post_", "_pre_")
            if time == "adjacent":
                tag = tag.replace("_delay_", "_new_").replace("_post_", "_delay_").replace("_new_", "_post_")
            if mode == "same":
                who = "gear" if who != "team" else who
            if mode == "before" and who != "team":
                who = "past_" + who
            if mode == "any" and who != "team":
                who = "any"
            if mode == "coarse":
                tag = tag.replace("_reply", "_damage").replace("_support", "_damage")
            x = rate * delta(tag, k, who, k if lag == "old" else lag, shift)
            cols.append(x.clip(-cap, cap))
        return np.array(cols)

    for k, v in list(role.items()):
        role["past_" + k] = 7 * bank(g, v, 1)
    arr = make()
    d = dict(zip(("react", "revenge", "overlap", "motion", "delay", "utility", "conversion", "he"), arr, strict=True))
    d["team"] = arr[2:5].sum(0)
    d["person"] = arr.sum(0) - d["team"]
    d["pair"] = arr[:2].sum(0)
    d["joint"] = arr[:5].sum(0)
    d["full"] = arr.sum(0)
    d["half"] = d["full"] * 0.5
    d["strong"] = d["full"] * 1.5
    d["small"] = make(cap=0.025).sum(0)
    d["unclipped"] = make(cap=np.inf).sum(0)
    for k in range(1, 5):
        v = make(shift=k)
        d["swap" + str(k)] = v.sum(0)
        d["person_swap" + str(k)] = v.sum(0) - d["team"]
    for k, name in enumerate(list(d)[:8]):
        d["omit_" + name] = d["full"] - arr[k]
    for k in ("reverse", "adjacent"):
        d[k] = make(time=k).sum(0)
    for k in ("last", "wide", "before", "same", "any", "coarse"):
        d[k] = make(mode=k).sum(0)
    d["lag"] = make(lag=1).sum(0)
    d["old"] = make(lag="old").sum(0)
    ordered = 1.35 * total(center(bank(g, g["ordered"], 2)) * role["gear"])
    d["ordered"] = d["full"] - arr[1] + ordered.clip(-0.055, 0.055)
    return d


def screen(g, pool):
    """All combinations without using any winner labels or external forecasts."""
    cols = []
    role = roles(g)
    for k in (1, 2, 4):
        for a in pool.values():
            v = bank(g, a, k)
            cols.append(total(v))
            c = center(v)
            cols.extend(total(c * r) for r in role.values())
    return np.asarray(cols, dtype=np.float64).T.copy()


def score(g, z, s, d, policy):
    ix = z["flags"][s][1].any(0)
    r = g["r"][ix]
    inv = g["idx"][ix]
    flow = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
    p = load(f"sumacblend-{s}-{policy}", r, "average")[0]

    def apply(p, q):
        return np.clip(p + 4 * p * (1 - p) * q[inv], flow[:, 3], 1 - flow[:, 2])

    out = {k: apply(p, v) for k, v in d.items() if not k.endswith(("_mult", "_intercept"))}
    out["average"] = p
    for k, x in g["pairs"].items():
        out[k] = np.clip(p + 4 * p * (1 - p) * x[ix], flow[:, 3], 1 - flow[:, 2])
    return out


def setup():
    z = read()
    z["ids"] = roster()[z["r"]]
    g = roster_history(z)
    g["alder"] = alder(g)
    g["past_data"] = events(g)
    g["sumac"] = features(g, g["past_data"])
    pool = responses(g)
    g["pairs"] = personal(z, g)
    return z, g, pool


def personal(z, g):
    """Fixed pre-scoring comparison. Rank the closest surviving T / CT pair."""
    e, row, *_ = g["events"]
    _, _, src, tgt, gun, kind, hp = e.T
    legal = (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (tgt >= 0) & (src // 5 != tgt // 5)
    matrix = np.zeros((len(g["first"]), 10, 10))
    np.add.at(matrix, (row[legal], src[legal], tgt[legal]), hp[legal] / 100)
    t = matrix[:, :5, 5:]
    c = matrix[:, 5:, :5].transpose(0, 2, 1)
    net = t - c
    count = (t + c) > 0
    live = g["live"]
    xyz = z["x"][:, :, :3].astype(float)
    dist = np.linalg.norm(xyz[:, :5, None] - xyz[:, None, 5:], axis=3)
    valid = live[:, :5, None] & live[:, None, 5:]
    idx = np.where(valid, dist, np.inf).reshape(-1, 25).argmin(1)
    player, enemy = idx // 5, idx % 5
    mask = valid.any((1, 2))
    inv = g["idx"]
    i, j, keep, gap, *_ = g["log"]
    assert np.all(g["orient"][i[keep], j[keep]] == 1)
    result = {}
    for lag in (0, 1):
        eligibility = keep & (gap > lag) & (gap <= lag + 4)
        n = np.zeros_like(net)
        v = np.zeros_like(net)
        np.add.at(v, i[eligibility], net[j[eligibility]])
        np.add.at(n, i[eligibility], count[j[eligibility]])
        price = 0.04 * v / (2 + n)
        if lag == 1:
            result["pair_lag"] = mask * price[inv, player, enemy]
            continue
        result["nearest"] = mask * price[inv, player, enemy]
        result["pair_swap"] = mask * price[inv, player, (enemy + 1) % 5]
        result["pair_team"] = mask * price.mean((1, 2))[inv]
        # Independent loop over each history, confirming no current or
        # later round in the arithmetic.
        for k in range(len(v)):
            history = (
                (g["code"] == g["code"][k])
                & (g["phase"] == g["phase"][k])
                & (g["rr"] < g["rr"][k])
                & (g["rr"] >= g["rr"][k] - 4)
            )
            assert np.max(abs(v[k] - net[history].sum(0))) < 1e-8
            assert np.array_equal(n[k], count[history].sum(0))
    return result


def fit(g, z, d, s):
    """Outer training only. Estimate economy offsets and winner price."""
    first = g["first"]
    inv = g["idx"]
    m = g["rr"]
    y = g["y"][first]
    i, j, keep, gap, _, died, *_ = g["log"]
    gear = g["gear0"]
    cash = g["cash"]
    premium = g["premium"]
    hp = g["hp"][first]
    size = g["live"][first]
    score = g["lead"][first]

    def net(v):
        return team(v).sum(2)

    def prior(v, k):
        return np.bincount(i, v[j] * (gap <= k) * keep, minlength=len(first))

    stock = net(gear) / 25000
    money = net(cash) / 25000
    buy = diff(stock)
    rich = diff(money)
    count = net(premium) / 5
    balance = diff(count)
    body = np.c_[
        np.ones(len(m)),
        stock,
        money,
        count,
        buy,
        buy**2,
        buy**3,
        rich,
        balance,
        diff(net(hp)) / 100,
        diff(net(size)),
        diff(net(g["freeze"][:, :, 12])),
        net(g["freeze"][:, :, 10]) / 5,
        team(gear).std(2) / 5000,
        np.isin(m, [13, 1]),
        m > 12,
        m / 12,
        score / 6,
        g["critical"][first],
    ]
    trends = np.column_stack(
        [prior(v, k) / np.sqrt(k) for v in (y - 0.5, buy, rich, balance, diff(net(~died)) / 5) for k in (1, 2, 4)]
    )
    # Match Alderbuy's main controls without any held prediction in fitting.
    prior = g["alder"]
    current = np.c_[body, trends, 10 * prior["bridge"], 10 * prior["out_incl"]]
    results = {}

    def ridge(x, y, mask, penalty=4):
        a = x[mask]
        reg = np.eye(a.shape[1]) * penalty
        reg[0, 0] = 0
        return np.linalg.solve(a.T @ a + reg, a.T @ y[mask])

    simple = np.c_[body, trends]
    current = np.c_[current, 10 * g["sumac"]["broad"]]
    train, test = z["flags"][s]
    u = train[:, first]
    h = test[:, first]
    scan = g["screen"]
    # Select sparse terms using training first clocks only. Do not select
    # via upstream held predictions which may have seen an outer test demo.
    residual = np.zeros(u.shape)
    for k, use in enumerate(u):
        residual[k, use] = y[use] - simple[use] @ ridge(simple, y, use)
    norm2 = u.astype(float) @ (scan**2)
    norm = (norm2 / u.sum(1)[:, None]).clip(1.0e-8) ** 0.5
    assoc = (residual @ scan) / norm
    eligible = (u.astype(float) @ (scan != 0).astype(float)) >= 0.1 * u.sum(1)[:, None]
    for k, (use, hold) in enumerate(zip(u, h, strict=True)):
        if not hold.any():
            continue
        assert np.array_equal(use[inv], train[k]) and np.array_equal(hold[inv], test[k])
        assert not np.intersect1d(g["frame"].series[train[k]], g["frame"].series[test[k]]).size

        def store(name, v, hold=hold):
            if name not in results:
                results[name] = np.full(len(m), np.nan)
            results[name][hold] = v[hold]

        base = current @ ridge(current, y, use)
        for key in (
            "full",
            "lag",
            "swap1",
            "person",
            "team",
            "reverse",
            "adjacent",
            "unclipped",
            "small",
            "coarse",
            "before",
        ):
            v = d[key]
            ctx = np.c_[current, 10 * v]
            store("fit_" + key, ctx @ ridge(ctx, y, use) - base)
            store("clean_" + key, v - current @ ridge(current, v, use))
        for j in (8, 32, 128):
            order = np.argsort(-np.abs(assoc[k]) * eligible[k], kind="stable")[:j]
            assert eligible[k, order].all()
            standardized = (scan[:, order] / norm[k, order]).clip(-3, 3)
            q = standardized @ np.sign(assoc[k, order]) / j**0.5
            store("scan" + str(j), 0.04 * q)
            x = np.c_[simple, q]
            store("train" + str(j), x @ ridge(x, y, use) - simple @ ridge(simple, y, use))
        for key in ("full", "swap1", "lag"):
            v = 10 * d[key]
            store("loc_" + key, v * 0.15)
    results["scan"] = results["scan8"]
    results["cleans"] = 1.5 * results["clean_full"]
    return results


def report(rows, g, s, policy, ix, b):
    inv = g["idx"][ix]
    f = g["frame"].iloc[ix].reset_index(drop=True)
    y = g["y"][ix]
    rr = g["rd"][ix]
    start = g["first"][inv] == np.flatnonzero(ix)
    full = g["live"][ix].sum(1) == 10
    clock = g["clock"][ix]
    balance = abs(total(g["gear0"])[inv]) <= 5000
    p = b["average"]
    masks = dict(
        all=rr > 0,
        opening=start,
        first_half=rr <= 12,
        prefix=rr <= 14,
        second=(rr >= 13) & (rr <= 24),
        late=(rr >= 19) & (rr <= 24),
        early=rr <= 6,
        front=(rr > 6) & (rr <= 12),
        full=full,
        loss=~full,
        close=abs(p - 0.5) < 0.1,
        balanced=balance,
        unequal=~balance,
        short=clock <= 25,
        long=clock > 25,
        clinch=g["critical"][ix],
        changed=np.isin(team(g["premium"]).sum(2)[inv], np.arange(1, 5)).any(1),
    )
    if s == "strict" and policy == "clock":
        for key in sorted(f["map"].unique()):
            masks["omit_" + key] = f["map"].to_numpy() != key
    for scope, m in masks.items():
        if (s != "strict" or policy == "review") and scope not in ("all", "opening", "first_half", "second", "late"):
            continue

        choices = ["full", "scan8", "nearest"]
        if scope == "all":
            choices += list(b)
        checks = [("average", q) for q in choices if q != "average"]
        if scope == "all":
            checks.extend(
                (q, "full")
                for q in b
                if q.startswith(("swap", "omit_"))
                or q
                in (
                    "ordered",
                    "person",
                    "team",
                    "reverse",
                    "adjacent",
                    "lag",
                    "old",
                    "coarse",
                    "before",
                    "any",
                    "same",
                    "last",
                    "wide",
                    "small",
                )
            )
            checks.extend((q, "fit_full") for q in b if q.startswith("fit_") and q != "fit_full")
            checks.extend((q, "clean_full") for q in b if q.startswith("clean_") and q != "clean_full")
            checks.extend((q, "nearest") for q in ("pair_lag", "pair_swap", "pair_team"))
            checks.extend((q, "strong") for q in ("loc_lag", "loc_swap1", "scan8", "full"))
        checks = list(dict.fromkeys(checks))
        frame = f.iloc[m]
        terms = {k for pair in checks for k in pair}
        weights0 = weights(frame) if policy == "review" else np.ones(len(frame))
        evaluate(rows, s, policy, scope, frame, y[m], {k: b[k][m] for k in terms}, checks, weights0)


def selection(g, earlier=False):
    """Series sign sensitivity after searching the complete panel, retrospective only.

    Hold each forecast, feature and exposure fixed. Reverse the direction
    of all winner residuals in a randomly chosen subset of whole series.
    Score the top 8 terms (5 for the earlier panel) again *each time*. Compare the linearized Brier
    changes before feasibility clipping. Binary residuals are asymmetric,
    so this is a scale diagnostic for selection, not a randomization test.
    """
    f = g["frame"]
    a = g["idx"]
    tag = "alderblend" if earlier else "sumacblend"
    key = "both" if earlier else "average"
    width = 5 if earlier else 8
    task = "sumac_sensitivity" if earlier else "sign_sensitivity"
    p = load(f"{tag}-strict-clock", g["r"], key)[0]
    q = load(f"{tag}-strict-review", g["r"], key)[0]
    w = weights(f)
    w = w / w.sum()
    y = g["y"]
    if earlier:
        pool = {k: v for k, v in g["past_data"].items() if v.shape == g["premium"].shape}
        pool["cheap_hit"] = pool["post_weak"] * (g["gear0"] < 3000)
        x = screen(g, pool)
    else:
        x = g["screen"]
    delta = np.bincount(a, 4 * p * (1 - p) * (y - p) / len(y))
    review = np.bincount(a, 4 * q * (1 - q) * (y - q) * w)
    mass = np.bincount(a, (4 * p * (1 - p)) ** 2 / len(y))
    weight = np.bincount(a, (4 * q * (1 - q)) ** 2 * w)
    series = pd.factorize(f.series.iloc[g["first"]])[0]
    norm = np.sqrt(mass @ x**2) + 1e-8
    rng = np.random.default_rng(42580)
    sign = rng.choice((-1.0, 1.0), size=(1001, series.max() + 1))
    sign[0] = 1
    flip = sign[:, series]
    scores = (flip * (delta + review)) @ x / norm
    order = np.argpartition(-abs(scores), width - 1, axis=1)[:, :width]
    # Check the unsigned data ranking against a direct computation on pauses.
    for col in order[0]:
        raw = x[a, col]
        pc = 4 * p * (1 - p) * raw
        pr = 4 * q * (1 - q) * raw
        observed = (np.mean((y - p) * pc) + w @ ((y - q) * pr)) / (np.sqrt(np.mean(pc**2)) + 1.0e-8)
        np.testing.assert_allclose(observed, scores[0, col], atol=1.0e-10)
    direction = np.sign(np.take_along_axis(scores, order, axis=1))
    history = np.zeros_like(flip)
    for j in range(width):
        col = order[:, j]
        history += np.clip(x[:, col].T * (0.012 * direction[:, j] / norm[col])[:, None], -0.055, 0.055)
    out = []
    for policy, res, risk in (("clock", delta, mass), ("review", review, weight)):
        for factor in (1.0, 1.5):
            v = factor * history
            gain = 2 * np.sum(res * flip * v, axis=1) - v**2 @ risk
            out.append(
                dict(
                    split="strict",
                    policy=policy,
                    task=task,
                    scope="all",
                    ref="linearized",
                    model=f"top{width}_" + str(factor),
                    n=len(f),
                    series=series.max() + 1,
                    gain=gain[0],
                    draws=len(gain) - 1,
                    terms=x.shape[1],
                    median_sign=np.median(gain[1:]),
                    sign05=np.quantile(gain[1:], 0.05),
                    sign95=np.quantile(gain[1:], 0.95),
                    share_ge=np.mean(gain[1:] >= gain[0]),
                )
            )
    # Exact feasible clipping changes the result for extreme probabilities.
    # Keep forecasts fixed across sign draws, flipping only label residuals.
    for policy, b, w0 in (("clock", p, np.ones(len(y)) / len(y)), ("review", q, w)):
        flow = load(f"yarnflow-strict-{policy}", g["r"], "relay_none")[0] @ LINK
        gains = []
        for start in range(0, len(history), 32):
            stop = start + 32
            delta = 4 * b * (1 - b) * history[start:stop, a]
            change = np.clip(b + delta, flow[:, 3], 1 - flow[:, 2]) - b
            residual = (y - b) * flip[start:stop, a]
            gain = (2 * residual * change - change**2) @ w0
            if start == 0:
                check = (y - b) ** 2 - (y - b - change[0]) ** 2
                np.testing.assert_allclose(gain[0], check @ w0)
            gains.extend(gain.tolist())
        gain = np.asarray(gains)
        out.append(
            dict(
                split="strict",
                policy=policy,
                task=task,
                scope="all",
                ref="feasible",
                model=f"top{width}_1.0",
                n=len(f),
                series=series.max() + 1,
                gain=gain[0],
                draws=len(gain) - 1,
                terms=x.shape[1],
                median_sign=np.median(gain[1:]),
                sign05=np.quantile(gain[1:], 0.05),
                sign95=np.quantile(gain[1:], 0.95),
                share_ge=np.mean(gain[1:] >= gain[0]),
            )
        )
    return out


def main():
    z, g, pool = setup()
    raw = components(g, pool)
    g["screen"] = screen(g, pool)
    rows = selection(g) + selection(g, True)
    for s in z["flags"]:
        ix = z["flags"][s][1].any(0)
        r = g["r"][ix]
        d = {**raw, **fit(g, z, raw, s)}
        for policy in ("clock", "review"):
            b = score(g, z, s, d, policy)
            assert all(v.shape == r.shape and np.all((v >= 0) & (v <= 1)) for v in b.values())
            tmp = OUT / f"ebonybuy-{s}-{policy}-part-local.npz"
            np.savez(tmp, r=r, **b)
            tmp.replace(OUT / f"ebonybuy-{s}-{policy}-local.npz")
            report(rows, g, s, policy, ix, b)
    table = pd.DataFrame(rows)
    for field in ("draws", "terms", "n", "rounds", "demos", "series", "changed", "changed_rounds", "up", "demo_up"):
        table[field] = table[field].astype("Int64")
    table.to_csv(OUT / "ebonybuy.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
