"""Spruce. Are late changes to the historical adjustment supported?

Only development folds. Forecast T wins at regular preplant pauses,
conditioning on information up to each pause. Both is Mapleblend Both.
Freeze replaces Both in regulation rounds 19 to 24 with Maplestart
Without when T and CT freeze-end equipment totals differ by more than
3750. Without retains the earlier low-gear survival term, inventory
changes and centering but omits the Juniper early-damage adjustment
and Maple recency adjustment. The route term is inactive this late.
Budget uses the first sampled live roster instead of freeze. Stable
inverts the gear gate. Lag_freeze applies it one round late. Round_plain
always replaces in the tail. Round_reset only removes Maple additions.
Opening_full and opening_active split freeze by whether all ten live.

Freeze_dp moves partway from Both to Without at the same Freeze gate.
The fraction is the probability as of halftime of reaching this round.
Fit a logistic transition on other development series allowed by each
outer split, one row per observed regulation second-half round. Propagate
score and previous winner forward, killing mass at either team's 13th
win. This does not fit to current demo outcomes. Evaluate reach from all
halftimes, with future demo length only used as a retrospective label.
Fair uses independent fair rounds given actual halftime score. Null
under reach assumes fair play starting tied. Mix_dp and likely_plain
use predicted reach and fair reach without the equipment gate. Time_draw
uses the learned transition with a fictitious 6-6 start to control for
round number. Time_flat uses a 6-6 start with fair independent rounds.
Time_linear tapers replacement from 1 at round 19 to 1/6 at 24.
Linear_lag moves the gear condition one round back. Linear_stable flips
the gear condition. Linear_all applies the taper regardless of gear.
Time_stale uses reach two rounds earlier. Time_empirical
smooths the outer training survival frequencies over halftime margins.
These diagnostics need not identify or correct all selection bias.

Rolling and channel weigh the fallback using a demo-prefix least squares
coefficient shrunk toward 0.5, from paired residuals at previous first
pauses. No fitting on future or current round labels. The earlier-pause
residual controls use side or club orientation through side switches.
All p changes stay inside the original feasible limits.

Tail means observed rounds 19 to 24 only. First evaluates one pause per
tail round. Pair uses 19 and 20, rest 21 through 24. Asym uses Freeze's
eligible rounds. Clock gives equal weight to each pause. Review balances
series, rounds and pauses. IPW divides either weight by fitted reach,
capped at 5. Round weights the first pause equally per round number.
Standard additionally restores the halftime absolute margin distribution
(0-2, 4, 6+) per number with support in every stratum. These cannot
recover unplayed rounds. Drop3 excludes the three largest positive demo
contributions with fixed remaining relative weights. Positive gain favors
the model. Series bootstrap intervals condition on predictions and weights,
omitting refit and search uncertainty. Hundreds of settings inspected,
including the gear threshold and round cutoffs. Panels overlap. No
independent test or causal interpretation.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT
from larchearly16 import LINK
from lindenstart16 import setup
from order16 import weights
from reefgrid16 import read as roster
from scipy.special import expit
from scipy.stats import binom
from tidetail16 import intervals
from zephyrflow16 import calibrate


def bridge(g):
    # Probability of reaching this number of rounds conditional on half score.
    a = g["first"]
    rr = g["rd"][a]
    prior = g["past"] & (rr <= 12)
    score = prior @ (1.0 - g["y"][a])
    assert ((rr <= 12) | (score <= 12)).all()
    t = np.clip(rr - 13, 0, 11)
    lo = t - score
    hi = 12 - score
    # Finite horizon bridge requires each side still below 13.
    out = {}
    for tag, p in dict(fair=0.5, skill=(score + 6) / 24, tilt=0.55, reverse=(18 - score) / 24).items():
        support = binom.cdf(hi, t, p) - binom.cdf(lo - 1, t, p)
        expected = (
            t
            * p
            * (binom.cdf(hi - 1, np.maximum(t - 1, 0), p) - binom.cdf(lo - 2, np.maximum(t - 1, 0), p))
            / np.maximum(support, 1e-8)
        )
        out[tag] = np.where((rr > 12) & (rr <= 24), support, 1)
        out[tag + "_bias"] = np.where((rr > 12) & (rr <= 24), expected - t * p, 0)
        assert out[tag].min() > 0
    out["half"] = np.where(rr > 12, 2 * score - 12, 0.0)
    return out


def start(z, s):
    use = z["flags"][s][1].any(0)
    g = setup(z, use)
    a = g["first"]
    rr = g["rd"][a]
    y = g["y"][a]
    code = g["code"]
    i, j = np.where(g["past"])
    lag = rr[i] - rr[j]
    assert (lag > 0).all() and (code[i] == code[j]).all()
    o = g["orient"][i, j]
    g.update(i=i, j=j, lag=lag, o=o, rr=rr, win=y)
    g["bridge"] = bridge(g)
    return g


def reach(g, z, s):
    """Outer training transitions only. Reach probability from halftime."""
    x = g["rr"]
    y = g["win"]
    a = g["first"]
    step = x - 13
    half = (g["bridge"]["half"] / 2 + 6).astype(int)
    lead = g["lead"][a]
    wins = (x - 1 + lead) / 2
    last = (g["past"] & ((x[:, None] - x) == 1)) @ (2 * y - 1)
    last = np.where(x == 13, 0, last)

    def design(half, t, wins, last):
        side = 2 * half - 12
        diff = 2 * wins - 12 - t
        return np.stack(
            [
                np.ones_like(t),
                side / 6,
                diff / 6,
                last,
                last * (t < 3),
                last * (t > 6),
                t / 10,
                (t == 0).astype(float),
                np.sign(diff) * (np.maximum(wins, 12 + t - wins) == 12),
                side / 6 * (t == 0),
                side / 6 * last,
            ],
            axis=-1,
        )

    xx = design(half, step, wins, last)
    out = {k: np.ones(len(x)) for k in ("reach", "empirical", "null", "old")}
    out["reach_win"] = np.full(len(x), 0.5)
    out["adj"] = np.zeros(len(x))
    out["curve"] = np.zeros((len(x), 12))
    out["reach_inv"] = np.ones(len(x))
    first = g["first"]
    r = z["flags"][s][1].any(0)
    assert np.array_equal(z["r"][r], g["r"]) and z["flags"]["strict"][1].any(0).all()

    # Strict development rows span both training and test demos.
    template = z["master"]
    h = template["rr"]
    hstep = h - 13
    hhalf = (template["bridge"]["half"] / 2 + 6).astype(int)
    hlead = template["lead"][template["first"]]
    hwins = (h - 1 + hlead) / 2
    hlast = (template["past"] & ((h[:, None] - h) == 1)) @ (2 * template["win"] - 1)
    hx = design(hhalf, hstep, hwins, np.where(h == 13, 0, hlast))
    legal = (h >= 13) & (h <= 24)
    for train, test in zip(*z["flags"][s], strict=True):
        if not test.any():
            continue
        keep = train[template["first"]] & legal
        hold = test[r][first] & (step >= 0) & (step < 12)
        if not hold.any():
            continue
        assert not np.intersect1d(
            template["frame"].series.to_numpy()[template["first"]][keep], g["frame"].series.to_numpy()[a][hold]
        ).size
        # Logistic ridge with an unpenalized intercept. Explicit Newton steps
        # keep numerical behavior independent of the sklearn version.
        X = hx[keep]
        target = template["win"][keep]
        beta = np.zeros(X.shape[1])
        reg = np.eye(len(beta)) / 0.35
        reg[0, 0] = 0.0
        for _ in range(30):
            proba = expit(X @ beta)
            hessian = X.T @ (X * (proba * (1 - proba))[:, None]) + reg
            change = np.linalg.solve(hessian, X.T @ (target - proba) - reg @ beta)
            beta += change
            if np.max(abs(change)) < 1e-10:
                break
        else:
            raise RuntimeError("Score transition fit did not converge")
        out["reach_win"][hold] = expit(xx[hold] @ beta)
        # State on entering round 13+t. At t=0, previous sign is zero.
        bs, v, l = np.indices((13, 13, 3))
        dist = np.zeros_like(bs, dtype=float)
        dist[np.arange(13), np.arange(13), 1] = 1.0
        rates = []
        for t in range(12):
            rate = dist.sum((1, 2))
            rates.append(rate)
            out["curve"][hold & (step == 0), t] = rate[half[hold & (step == 0)]]
            slot = hold & (step == t)
            out["reach"][slot] = rate[half[slot]]
            out["adj"][slot] = ((v * dist).sum((1, 2)) / rate - np.arange(13) - t * 0.5)[half[slot]]
            prior = keep & (hstep == 0)
            arrived = keep & (hstep == t)
            distance = np.abs(hhalf[:, None] - np.arange(13))
            kernel = np.exp(-0.5 * distance**2)
            estimated = ((arrived @ kernel) + 3 * rate) / (prior @ kernel + 3)
            out["empirical"][slot] = estimated[half[slot]]
            out["null"][slot] = rate[6]
            out["old"][slot] = rates[max(0, t - 2)][half[slot]]
            out["reach_inv"][slot] = np.minimum(5, 1 / rate[half[slot]])
            prob = expit(design(bs, np.full_like(bs, t), v, l - 1) @ beta)
            after = np.zeros_like(dist)
            after[:, 1:, 2] = (dist * prob).sum(2)[:, :-1]
            after[:, :, 0] = (dist * (1 - prob)).sum(2)
            after[:, v[0, :, 0] < (t + 1)] = 0
            dist = after
        assert np.all(np.diff(np.asarray(rates), axis=0) < 1e-7)
    assert np.all((out["reach"] > 0) & (out["reach"] < 1.000001))
    initial = step == 0
    assert (out["curve"][initial, 0] == 1).all()
    g["bridge"].update(out)


def predictions(g, s, policy):
    r = g["r"]
    a = g["first"]
    inv = g["idx"]
    y = g["win"]
    rr = g["rr"]
    i, j, o, lag = (g[k] for k in ("i", "j", "o", "lag"))
    flow = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK

    def clip(q):
        return q.clip(flow[:, 3], 1 - flow[:, 2])

    p, center, light = load(f"mapleblend-{s}-{policy}", r, "both", "soft_center", "history")
    plain = load(f"rowanblend-{s}-{policy}", r, "credit")[0]
    narrow = load(f"juniperblend-{s}-{policy}", r, "narrow")[0]
    bare = load(f"maplestart-{s}-{policy}", r, "without")[0]
    out = dict(both=p)

    def roll(v, weight=1):
        return np.bincount(i, v[j] * weight, minlength=len(rr))

    def additive(name, offset):
        out[name] = clip(p + 4 * p * (1 - p) * offset[inv])

    br = g["bridge"]
    score = g["lead"][a]
    clock = g["clock"]
    buy = g["starting"]
    point = g["critical"][a]
    last = roll(y - 0.5, (lag == 1) * o)
    phase = np.where(rr <= 24, (rr - 1) // 12, 2 + (rr - 25) // 3)
    late = (rr >= 19) & (rr <= 24)

    def within(v, use):
        return np.bincount(inv, v * use) / np.maximum(1, np.bincount(inv, use.astype(float)))

    for ref, f in dict(both=p, base=bare).items():
        prob = f[a]
        error = y - prob
        noise = prob * (1 - prob)
        for tag, w in dict(side=1, club=o, active=phase[i] == phase[j]).items():
            inc = roll(error, w) / (10 + 4 * roll(noise, np.abs(w)))
            additive(ref + "_" + tag + "_tail", inc * late)
            additive(ref + "_" + tag + "_flip", -inc * late)
    for k, w in dict(side=1, club=o).items():
        for tag, val in dict(mean=within(p, np.ones_like(clock, dtype=bool)), short=within(p, clock <= 25)).items():
            additive("res_" + tag + "_" + k, roll(y - val, w) / (10 + roll(np.ones(len(a)), np.abs(w))))
    out["round_reset"] = clip(p + (center - p) * late[inv])
    for tag, w in dict(
        round=late, likely=br["fair"] * late, hard=late * (abs(buy) > 0.2), chase=late * (score < 0)
    ).items():
        out[tag + "_plain"] = clip(p + (bare - p) * w[inv])

    def mix(key, c):
        out[key] = clip(p + (bare - p) * c[inv])

    def mixp(key, c):
        out[key] = clip(p + (bare - p) * c)

    w = br["reach"]
    hard = abs(buy) > 0.2
    unc = 4 * p * (1 - p)
    gear = (abs(buy) / 0.4).clip(0, 1)

    for tag, val in dict(
        dp=w,
        streak=br["empirical"],
        skill=br["skill"],
        tilt=br["tilt"],
        reverse=br["reverse"],
        old=br["old"],
        null=br["null"],
        low=1 - w,
        gate=hard * w,
        joint=np.maximum(hard, w),
        pooled=0.5 * (hard + w),
        buy=gear,
    ).items():
        mix("mix_" + tag, late * val)
    for x in (16, 17, 18, 19, 20, 21, 22):
        v = (rr >= x) & (rr <= 24)
        mix("from" + str(x), w * v)
        mix("hard" + str(x), hard * v)
        mix("fixed" + str(x), v)
    for k in (0.1, 0.15, 0.25, 0.3, 0.4):
        mix("buy" + str(k), late * (abs(buy) > k))
    for tag, k in dict(prior=bare, simple=plain, inventory=narrow).items():
        dev = roll(y - k[a], phase[i] == phase[j])
        mixp(tag + "_mismatch", late[inv] * ((p - bare) * dev[inv] > 0))

    # Freeze is earlier than any first eligible pause. Monitor possible gear
    # imbalance from early deaths explicitly.
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r[a], 0, :, 2].astype(float)
    diff = freeze @ g["sign"] / 25000
    g["freeze"] = diff
    feasible = abs(buy) > 0.15
    initial = abs(diff) > 0.15
    # Prefix-only comparison between residuals at previous stops and latest
    # first-clock inventory. Include short and late round diagnostics.
    pre = phase[i] == phase[j]
    half = roll(y - bare[a], pre)

    surprise = roll(y - bare[a], (lag <= 3) * pre)
    for name, factor in dict(
        budget=feasible,
        freeze=initial,
        lagged=roll(feasible.astype(float), lag == 1),
        means=roll(np.abs(buy), lag <= 3) > 0.45,
        alive=g["count"][a] != 0,
        no_loss=feasible & (np.sum(g["live"][a], axis=1) == 10),
        drop=(initial != feasible),
        average=0.5 * (initial.astype(float) + feasible),
        cover=initial | feasible,
        overlap=initial & feasible,
        unbalanced=np.clip(abs(buy) / 0.25, 0, 1),
        constant=(abs(buy) <= 0.15),
        score_low=(abs(score) <= 2),
        rank=feasible * w,
        pooled=(feasible + w) * 0.5,
        relative=(abs(buy) > 0.15) * np.sqrt(w),
        slow=(last * np.sign(buy) < 0),
        survival=1 / w.clip(0.5),
        gear_chase=(score * buy < 0),
    ).items():
        mix(name, late * factor)
    out["reverse_budget"] = clip(p + late[inv] * feasible[inv] * (p - bare))
    out["reduced"] = clip(p + late[inv] * feasible[inv] * (center - p))
    out["partial"] = clip(p + late[inv] * feasible[inv] * (light - p))
    out["now"] = clip(p + late[inv] * (abs(g["current"]) > 0.15) * (bare - p))
    for n in range(16, 24):
        mix("budget" + str(n), ((rr >= n) & (rr <= 24)) * feasible)
        mix("halt" + str(n), ((rr <= n) & late) * feasible)
    for lab, var in dict(
        half=half, within=surprise, score=score, side=roll(y - 0.5, pre), strength=br["half"], last=last, margin=buy
    ).items():
        agrees = (p - bare) * var[inv] > 0
        mixp(lab + "_yes", late[inv] * agrees)
        mixp(lab + "_no", late[inv] * ~agrees)
        mixp(lab + "_pool", late[inv] * (agrees.astype(float) + feasible[inv]) / 2)
    for t in (0.10, 0.125, 0.16, 0.20, 0.25, 0.30):
        mix("freeze_" + str(t), late * (abs(diff) > t))
    for nr in range(16, 23):
        mix("start_" + str(nr), initial * ((rr >= nr) & (rr <= 24)))
    mix("lag_freeze", late * roll(initial.astype(float), lag == 1))
    mix("stable", late * (~initial))
    mix("reset_all", initial)
    mix("reset_second", initial * ((rr >= 13) & (rr <= 24)))
    mix("freeze_dp", initial * late * w)
    mix("freeze_reverse", initial * late * (1 - w))
    mix("freeze_half", initial * late * 0.5)
    mix("freeze_early", initial * (late & (rr <= 20)))
    mix("freeze_late", initial * (late & (rr > 20)))
    mix("freeze_count", initial * late * (abs(br["half"]) <= 2))
    mix(
        "freeze_cash",
        late * (abs(np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r[a], 0, :, 3] @ g["sign"]) > 3750),
    )
    out["freeze_reset"] = clip(p + late[inv] * initial[inv] * (center - p))

    # Test whether this is a short-lived opening effect. All information
    # here is contemporaneous or earlier, including the current alive count.
    age = clock - clock[a][inv]
    full = g["live"].sum(1) == 10
    clean = (g["hp"] * g["live"]).sum(1) == 1000
    activity = np.abs(g["current"] - diff[inv])
    gate = (late & initial)[inv]
    m0 = np.abs(p - p[a][inv])
    for tag, v in dict(
        fresh=(age <= 0),
        early=(age <= 15),
        slow=(age <= 30),
        fast=(age <= 5),
        late=age > 15,
        active=~full,
        full=full,
        intact=clean,
        after=~clean,
        stable=activity < 0.1,
        same=np.sign(g["current"]) == np.sign(diff[inv]),
        change=m0 > 0.15,
        small=m0 <= 0.15,
        decay=2 ** (-age / 20),
        smooth=2 ** (-m0 / 0.2),
        reach=w[inv],
        near=unc,
        tail=(~point)[inv],
    ).items():
        mixp("opening_" + tag, v * gate)
        mixp("phase_" + tag, v * late[inv])

    # Uncertainty of demo continuation from the halftime checkpoint.
    # At a given score use all legal paths, regardless of subsequent duration.
    mid = (rr >= 13) & (rr <= 24)
    latest = (rr - 1 + abs(score)) / 2
    tail_pressure = np.clip((latest - 9) / 3, 0, 1)
    maturity = np.clip((rr - 16) / 4, 0, 1)
    for k, sig in dict(
        clock=maturity,
        both=maturity * w,
        exit=tail_pressure,
        reach=1 - w,
        peak=4 * w * (1 - w),
        near=(latest >= 11),
        equal=rr >= 19,
        typical=w * (rr >= 19) * (~point),
        earlier=w * (rr >= 18),
        smooth=w * expit(rr - 18),
        draw=br["null"] * (rr >= 19),
        equal_fair=br["fair"] * (rr >= 19),
        empirical=br["empirical"] * (rr >= 19),
        stale=br["old"] * (rr >= 19),
        simple=0.75 * (rr >= 19),
    ).items():
        mix("time_" + k, initial * mid * sig)
    # Does past equipment dominance explain which historical offset to trust?
    # Weighted least squares compares Both and its ablation ONLY on previous
    # completed rounds. Shrink each demo-local coefficient toward agnosticism.
    effect = bare[a] - p[a]
    for tag, wgt in dict(all=1, buy=initial[j], half=pre, last=lag <= 3, recent=lag <= 6, club=o > 0).items():
        dnum = roll(effect * (y - 0.5 * (bare[a] + p[a])), wgt)
        dden = roll(effect**2, wgt)
        rate = np.clip(0.5 + dnum / (0.25 + dden), 0, 1)
        mix("rolling_" + tag, late * rate)
        mix("channel_" + tag, late * rate * initial)
        mix("inverted_" + tag, late * (1 - rate) * initial)
        mix("fit_" + tag, mid * initial * rate)
    t = np.clip(rr - 13, 0, 11)
    fair_equal = binom.cdf(6, t, 0.5) - binom.cdf(t - 7, t, 0.5)
    mix("time_flat", fair_equal * initial * late)
    mix("time_linear", initial * late * np.clip((25 - rr) / 6, 0, 1))
    mix("time_trailing", initial * late * np.clip((rr - 18) / 6, 0, 1))
    # Shift the economic condition while preserving the same round taper.
    taper = np.clip((25 - rr) / 6, 0, 1) * late
    mix("linear_all", taper)
    mix("linear_lag", taper * roll(initial.astype(float), lag == 1))
    mix("linear_stable", taper * (~initial))
    mix("linear_half", taper * 0.5)
    out["linear_cash"] = clip(p + taper[inv] * (out["freeze_cash"] - p))
    check = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0, :, 2].astype(float)
    reset = np.abs(check[:, :5].sum(1) - check[:, 5:].sum(1)) > 3750
    rd = g["rd"]
    retained = np.where((rd >= 19) & (rd <= 24) & reset, (25 - rd) / 6, 0.0)
    np.testing.assert_allclose(out["time_linear"], p + (bare - p) * retained, atol=1e-7)
    return out


KEYS = [
    "both",
    "budget",
    "freeze",
    "round_plain",
    "round_reset",
    "likely_plain",
    "hard_plain",
    "mix_dp",
    "mix_null",
    "mix_streak",
    "mix_skill",
    "mix_reverse",
    "mix_old",
    "mix_low",
    "mix_buy",
    "mix_tilt",
    "half_yes",
    "half_pool",
    "half_no",
    "within_yes",
    "score_yes",
    "margin_yes",
    "score_no",
    "lagged",
    "alive",
    "no_loss",
    "overlap",
    "cover",
    "average",
    "now",
    "drop",
    "pooled",
    "rank",
    "relative",
    "unbalanced",
    "reduced",
    "partial",
    "constant",
    "survival",
    "reverse_budget",
    "base_active_flip",
    "simple_mismatch",
    "prior_mismatch",
    "inventory_mismatch",
    "res_short_club",
    "res_mean_side",
    "both_side_tail",
    "both_club_tail",
    "fixed19",
    "hard19",
    "from19",
    "mix_gate",
    "mix_joint",
    "mix_pooled",
    "chase_plain",
    "budget18",
    "budget20",
    "budget21",
    "halt20",
    "halt21",
    "halt22",
    "stable",
    "lag_freeze",
    "reset_all",
    "reset_second",
    "freeze_dp",
    "freeze_reverse",
    "freeze_half",
    "freeze_early",
    "freeze_late",
    "freeze_count",
    "freeze_cash",
    "freeze_reset",
    "freeze_0.1",
    "freeze_0.125",
    "freeze_0.16",
    "freeze_0.2",
    "freeze_0.25",
    "freeze_0.3",
    "start_16",
    "start_17",
    "start_18",
    "start_19",
    "start_20",
    "start_21",
    "start_22",
    "linear_lag",
    "linear_stable",
    "linear_all",
    "linear_cash",
    "linear_half",
    "time_flat",
    "time_linear",
    "time_trailing",
    "time_both",
    "time_smooth",
    "time_clock",
    "time_exit",
    "time_draw",
    "time_equal_fair",
    "time_empirical",
    "time_stale",
    "time_simple",
    "time_earlier",
    "time_peak",
    "rolling_all",
    "rolling_half",
    "rolling_recent",
    "channel_all",
    "channel_buy",
    "channel_half",
    "fit_all",
    "inverted_all",
    "opening_active",
    "opening_full",
    "opening_decay",
    "opening_early",
    "opening_late",
    "opening_fresh",
    "opening_same",
    "opening_tail",
    "opening_smooth",
    "buy0.1",
    "buy0.15",
    "buy0.25",
    "buy0.3",
    "buy0.4",
]


def evaluate(rows, s, policy, scope, f, y, bank, tests, w, task="win"):
    w = w / w.sum()
    code = pd.factorize(f.series)[0]
    demo = f.groupby(["series", "demo"]).ngroup().to_numpy()
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    if code.max() < 2:
        return
    terms = sorted(set(k for pair in tests for k in pair))
    values = {k: np.square(y - bank[k]) for k in terms}
    delta = np.column_stack([values[a] - values[b] for a, b in tests])
    ci = intervals(f, w, delta)
    cal = {k: calibrate(y, bank[k], w) for k in terms}
    for pos, (k, q) in enumerate(tests):
        diff = delta[:, pos]
        keep = np.abs(bank[q] - bank[k]) > 1e-8
        contrib = np.bincount(demo, w * diff)
        mass = np.bincount(demo, w)
        tail = np.argsort(-contrib)[3:]
        baseline = cal[k]
        model = cal[q]
        rows.append(
            dict(
                split=s,
                policy=policy,
                task=task,
                scope=scope,
                ref=k,
                model=q,
                n=len(f),
                rounds=len(np.unique(rd)),
                demos=len(mass),
                series=code.max() + 1,
                changed=keep.sum(),
                changed_rounds=len(np.unique(rd[keep])),
                base=w @ values[k],
                score=w @ values[q],
                gain=w @ diff,
                low=ci["series_low"][pos],
                high=ci["series_high"][pos],
                up=ci["series_up"][pos],
                demo_up=(contrib > 0).sum(),
                drop3=contrib[tail].sum() / max(1e-12, mass[tail].sum()),
                neff=1 / (np.bincount(rd, w) ** 2).sum(),
                obs=w @ y,
                base_mean=baseline["mean"],
                mean=model["mean"],
                base_ece=baseline["ece10"],
                ece=model["ece10"],
            )
        )


def reached(g, s, rows):
    # Retrospective follow-up label only. All demos have a round 13.
    br = g["bridge"]
    rr = g["rr"]
    a = g["first"]
    ix = rr == 13
    code = g["code"]
    assert len(np.unique(code)) == ix.sum()
    length = np.zeros(code.max() + 1)
    np.maximum.at(length, code, rr)
    f = g["frame"].iloc[a[ix]].reset_index(drop=True)
    count = br["half"][ix] / 2 + 6
    for nr in (19, 20, 21, 22, 23, 24):
        t = nr - 13
        y = (length[code[ix]] >= nr).astype(float)
        fair = binom.cdf(12 - count, t, 0.5) - binom.cdf(t - count - 1, t, 0.5)
        v = dict(
            fair=fair, dp=br["curve"][ix, t], null=np.full(len(y), binom.cdf(6, t, 0.5) - binom.cdf(t - 7, t, 0.5))
        )
        arrive = rr == nr
        np.testing.assert_allclose(v["dp"][y > 0], br["reach"][arrive])
        np.testing.assert_allclose(v["fair"][y > 0], br["fair"][arrive])
        evaluate(rows, s, "clock", str(nr), f, y, v, [("null", "dp"), ("fair", "dp")], np.ones(len(f)), task="reach")


def report(g, s, policy, f, rows):
    if policy == "clock":
        reached(g, s, rows)
    rd = g["rd"]
    y = g["y"]
    inv = g["idx"]
    tail = (rd >= 19) & (rd <= 24)
    br = g["bridge"]
    hard = abs(g["freeze"][inv]) > 0.15
    first = g["first"][inv] == np.arange(len(rd))
    scopes = dict(
        all=rd > 0,
        tail=tail,
        first=tail & first,
        asym=tail & hard,
        pair=tail & (rd <= 20),
        rest=tail & (rd >= 21),
        prefix=rd <= 18,
        late_point=tail & g["critical"],
        late_open=tail & ~g["critical"],
        ipw=tail,
        round=tail,
        standard=tail,
    )
    if s == "strict":
        scopes.update(
            dict(
                likely=tail & (br["reach"][inv] > 0.5),
                rare=tail & (br["reach"][inv] <= 0.5),
                omit=tail & ~g["frame"]["map"].isin(["mirage", "ancient"]).to_numpy(),
            )
        )
        scopes.update({f"omit_{n}": tail & (rd != n) for n in range(19, 25)})
    for scope, mask in scopes.items():
        if s != "strict" and scope not in ("all", "tail", "ipw", "pair", "rest", "first"):
            continue
        if policy == "review" and scope not in ("all", "tail", "ipw", "first", "pair", "rest"):
            continue
        table = g["frame"].iloc[mask]
        w = weights(table) if policy == "review" else np.ones(mask.sum())
        if scope == "ipw":
            w = w * br["reach_inv"][inv[mask]]
        if scope in ("round", "standard"):
            w = first[mask].astype(float)
            h = np.digitize(abs(br["half"]), [3, 5])
            freq = np.bincount(h[g["rr"] == 13])
            for t in range(19, 25):
                active = rd[mask] == t
                if scope == "round":
                    w[active] /= w[active].sum()
                else:
                    sel = h[inv[mask]][active]
                    counts = np.bincount(sel, w[active], minlength=len(freq))
                    if np.any((freq > 0) & (counts == 0)):
                        w[active] = 0
                    else:
                        w[active] *= (freq / counts.clip(1))[sel]
            if w.sum() < 1:
                continue
            mask = mask.copy()
            mask[mask] = w > 0
            w = w[w > 0]
            table = g["frame"].iloc[mask]
        keys = [
            "freeze",
            "freeze_dp",
            "time_draw",
            "time_flat",
            "time_linear",
            "mix_dp",
            "likely_plain",
            "budget",
            "round_plain",
            "stable",
        ]
        if scope == "all":
            keys = (
                KEYS[1:]
                if s == "strict"
                else [
                    "freeze",
                    "time_draw",
                    "time_flat",
                    "time_linear",
                    "time_stale",
                    "time_clock",
                    "budget",
                    "round_plain",
                    "round_reset",
                    "mix_dp",
                    "likely_plain",
                    "hard_plain",
                    "stable",
                    "mix_null",
                    "lag_freeze",
                    "freeze_dp",
                    "freeze_early",
                    "freeze_late",
                ]
            )
        if scope == "tail" and s == "strict":
            keys = KEYS[1:]
        if scope == "prefix":
            keys = ["reset_all", "reset_second", "start_16", "start_17", "start_18"]
        tests = [("both", k) for k in keys]
        if scope in ("all", "tail", "ipw", "round", "standard"):
            tests += [
                (k, "freeze_dp")
                for k in (
                    "time_draw",
                    "time_flat",
                    "time_linear",
                    "time_stale",
                    "freeze_half",
                    "lag_freeze",
                    "mix_dp",
                    "time_clock",
                    "time_equal_fair",
                )
            ]
            tests += [
                (k, "time_linear")
                for k in (
                    "time_trailing",
                    "linear_lag",
                    "linear_stable",
                    "time_draw",
                    "freeze",
                    "linear_all",
                    "linear_cash",
                    "linear_half",
                )
            ]
            tests += [
                (k, "freeze")
                for k in ("budget", "mix_dp", "round_plain", "round_reset", "lag_freeze", "freeze_cash", "freeze_dp")
            ]
        names = {k for pair in tests for k in pair}
        evaluate(rows, s, policy, scope, table, y[mask], {k: f[k][mask] for k in names}, tests, w)


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    z["master"] = start(z, "strict")
    rows = []
    for s in ("strict", "maps", "teams", "extra"):
        g = start(z, s)
        reach(g, z, s)
        for policy in ("clock", "review"):
            f = predictions(g, s, policy)
            selected = {k: v for k, v in f.items() if k in KEYS}
            assert set(selected) == set(KEYS)
            assert all(v.shape == g["r"].shape and np.all((v >= 0) & (v <= 1)) for v in selected.values())
            path = OUT / f"sprucestart-{s}-{policy}-local.npz"
            tmp = OUT / f"sprucestart-{s}-{policy}-part-local.npz"
            np.savez(tmp, r=g["r"], **selected)
            tmp.replace(path)
            report(g, s, policy, f, rows)
    pd.DataFrame(rows).to_csv(OUT / "sprucestart.csv", float_format="%.9f", index=False)


if __name__ == "__main__":
    main()
