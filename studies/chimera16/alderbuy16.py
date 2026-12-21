"""Alder. Prior injury sources, opponents reached and current weapons.

Forecast T round wins in development preplant clocks. At each new round
of a demo, reset the previous history at each side block (12 rounds in
regulation, 3 in overtime). Use the previous completed rounds through
their official round ends. No post-round deaths, saving or intentional
rearm assumed. Anonymous player slots match within each block. The premium
flag means AK, M4 variant or AWP in freeze-end equipment. Popfire provides
distinct opposing player_hurt links. A single source does not imply a
one-on-one duel. The logs include occasional zero HP events. The separate
Positive_protect sensitivity requires strictly positive HP for both roles.

Out_incl is the sum of three T-minus-CT terms:
    .06 times the count of previous premium holders dying in the last
    two rounds divided by (6 + number of rounds available up to two).
    .08 times single-source exposure of current premium starters. Count
    rounds with precisely one distinct firearm attacker over the previous
    four rounds for each player, divide by (6 + number available up to
    four), subtract their side's average, then sum for current holders.
    Subtract .08 times outgoing breadth of last round's casualties.
    Count distinct opponents hurt by each player per round, all sources,
    over the previous two rounds, normalize and center as above, then
    sum over players dying in the last completed round.
Joint requires firearm contacts also for outgoing breadth. Verify the
three-term computation via a separate replay of the historical updates.

Inclusive_protect applies Out_incl after multiplying by a training-only
slope clipped to [0,2], subtracting that offset's training mean and
disabling on current match point. The slope comes from a ridge first-
pause T-win model adding this single signal to equipment, roster, HP,
score, recent trends and Beech's raw simplified feature, using rounds
1-12 in legal training series. No held forecast in the fit. Apply the
offset via 4p(1-p) to held Beechblend Simple and clip to existing feasible
bounds. Scaled_out_incl omits centering and match-point masking. The
Protected comparisons repeat the whole weighting procedure. Fixed keeps
the original coefficient, recentering on training data. Wide_out shifts
the prior casualty mask within the team. Wide_in shifts premium roles.
Wide_lag shifts history windows one round earlier while retaining the
recipient masks. Previous exposure can coincide with the death itself.
These associations do not demonstrate perception or causal effects.

Positive gain means lower Brier. Opening uses the first available pause.
Review balances series, rounds and pauses. Drop3 omits the three largest
demo contributions. ECE uses ten fixed bins. Series intervals omit
refitting and substantial selection uncertainty (over 2000 exploratory
features screened). Price rows give min/max raw training slopes and the
mean after clipping, weighted by held rounds. Panels overlap. No reserve
data or independent confirmation.
"""

import numpy as np
import pandas as pd
from beechstart16 import diff, roster_history, spread, team, total
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT, development
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from tidetail16 import intervals
from zephyrflow16 import calibrate


def events(g):
    n = len(g["rr"])
    d = development()[0]
    a = g["first"]
    refs = d.groupby(["series", "demo", "round"]).indices
    ids = np.array(
        [min(refs[key]) for key in g["frame"].iloc[a][["series", "demo", "round"]].itertuples(index=False, name=None)]
    )
    e = np.load(OUT / "popfire-local.npz")["events"]
    row = pd.Index(ids).get_indexer(e[:, 0])
    assert (row >= 0).all()
    attacker = e[:, 2]
    victim = e[:, 3]
    gun = e[:, 4] == 1
    mask = (e[:, 5] == 0) & (attacker >= 0) & (victim >= 0) & (attacker // 5 != victim // 5)
    contacts = np.zeros((n, 10, 10), bool)
    flag = mask & gun
    contacts[row[flag], attacker[flag], victim[flag]] = True
    utility = np.zeros_like(contacts)
    utility[row[mask], attacker[mask], victim[mask]] = True
    positive = np.zeros_like(contacts)
    pos = mask & (e[:, 6] > 0)
    positive[row[pos], attacker[pos], victim[pos]] = True
    armed = np.zeros_like(contacts)
    pos &= gun
    armed[row[pos], attacker[pos], victim[pos]] = True
    return contacts, utility, positive, armed


def pooled(g):
    i, j, keep, gap, past, died, kills, deal, shots, won = g["log"]
    n = len(g["rr"])
    premium = g["premium"]
    gear = g["gear0"]
    contact, utility, positive, armed = events(g)
    incoming = contact.sum(1)
    hot = contact.sum(2)
    one = incoming == 1
    previous = past(died, keep & (gap == 1))
    assert np.array_equal(
        previous > 0,
        (~g["survive"])
        & (~np.isin(g["rr"], [1, 13])[:, None])
        & (((g["rr"] < 25) | ((g["rr"] - 25) % 3 != 0))[:, None]),
    )

    def history(x, span=2, lag=0, mask=None):
        m = keep if mask is None else mask
        m = m & (gap <= span + lag) & (gap > lag)
        return past(x, m) / (6 + np.bincount(i, m.astype(float), minlength=n))[:, None]

    def center(x):
        return x - spread(team(x).mean(2))

    def swap(x, k=1):
        return np.roll(team(x), k, axis=2).reshape(n, 10)

    def link(x, key):
        return 0.08 * total(center(x) * key)

    def income(x=premium & died, span=2, lag=0):
        return 0.06 * total(history(x, span, lag))

    def attach(x=one, role=premium, span=4, lag=0):
        return link(history(x, span, lag), role)

    def losses(x=hot, role=previous, span=2, lag=0):
        return -link(history(x, span, lag), role)

    # Exact raw baseline term used in Beech's independent training fits.
    old = (
        0.035 * total(history(premium & died, 4))
        + 0.08 * total(history((gear < 3000) & ~died, 4))
        + link(history(premium & (deal < 50)), previous)
    )
    part = income()
    held = attach()
    victims = losses()
    seq = part + held + victims
    d = dict(
        cost=part,
        single=held,
        breadth=victims,
        joint=seq,
        roles=held + victims,
        no_single=part + victims,
        no_breadth=part + held,
        half=seq * 0.5,
        heavy=seq * 1.5,
        reverse=-seq,
        team=part,
        lag=income(lag=1) + attach(lag=1) + losses(lag=1),
        distant=income(lag=2) + attach(lag=4) + losses(lag=2),
        lag_role=part + attach(lag=1) + losses(lag=1),
        lag_owner=part + held + losses(role=past(died, keep & (gap == 2))),
        lag_hot=part + held + losses(lag=1),
        lag_single=part + attach(lag=1) + victims,
        order=part + held + losses(role=past(died, keep & (gap == 2)), span=1),
        previous=part + held + losses(lag=1, span=1),
        same=part + held + losses(span=1),
        other_role=part + attach(role=previous) + losses(role=premium),
        wrong_cost=income(swap(premium) & died) + held + victims,
        gear_cost=income((gear >= 4000) & died) + held + victims,
        score_cost=income(~won) + held + victims,
        dead_cost=income(died) + held + victims,
        raw_previous=income(premium & died, 4) + held + victims,
    )
    for k in range(1, 5):
        rot = attach(role=swap(premium, k)) + losses(role=swap(previous, k))
        d[f"wrong{k}"] = part + rot
        d[f"swap_in{k}"] = part + attach(role=swap(premium, k)) + victims
        d[f"swap_out{k}"] = part + held + losses(role=swap(previous, k))
        d[f"all_wrong{k}"] = income(swap(premium, k) & died) + rot
    d["wrong"] = d["wrong1"]
    for key, v in dict(
        any=incoming > 0,
        none=incoming == 0,
        multi=incoming >= 2,
        two=incoming == 2,
        lone=one & died,
        direct=one & (contact & contact.transpose(0, 2, 1)).any(2),
        incl=utility.sum(1) == 1,
        armed=one & (contact.transpose(0, 2, 1) & premium[:, None]).any(2),
        other=one & ~(contact.transpose(0, 2, 1) & premium[:, None]).any(2),
        pair=one & (contact.transpose(0, 2, 1) & (previous[:, None] > 0)).any(2),
    ).items():
        d["in_" + key] = part + attach(v) + victims
    for key, v in dict(
        single=hot == 1,
        multi=hot >= 2,
        cap=hot.clip(0, 1),
        incl=utility.sum(2),
        kills=kills,
        damage=deal / 100,
        shots=shots / 15,
        heavy=(contact & premium[:, None, :]).sum(2),
        winner=won,
        opponent=incoming,
    ).items():
        d["out_" + key] = part + held + losses(v)
    for k in (1, 2, 3, 4, 5, 6):
        d[f"span{k}"] = income(span=k) + attach(span=k) + losses(span=k)
        d[f"window{k}"] = part + attach(span=k) + victims
    # Broader outgoing count includes each damaged opponent at most once.
    all_count = utility.sum(2)
    broad = losses(all_count)
    for v in range(1, 5):
        d[f"wide_swap{v}"] = part + attach(role=swap(premium, v)) + losses(all_count, swap(previous, v))
        d[f"wide_out{v}"] = part + held + losses(all_count, swap(previous, v))
    d.update(
        wide_lag=income(lag=1) + attach(lag=1) + losses(all_count, lag=1),
        wide_history=part + held + losses(all_count, lag=1),
        wide_death=part + held + losses(all_count, past(died, keep & (gap == 2))),
        wide_before=part + held + losses(all_count, span=1, lag=1),
        wide_now=part + held + losses(all_count, span=1),
        wide_control=part + held + losses(all_count, past(died, keep & (gap == 2)), span=1),
        wide_only=broad,
        wide_separate=broad - victims,
        wide_both=part + attach(utility.sum(1) == 1) + broad,
        wide_role=held + broad,
        wide_no_single=part + broad,
        wide_in=part + attach(role=swap(premium)) + broad,
        wide_multi=part + attach(incoming >= 2) + broad,
        wide_any=part + attach(incoming > 0) + broad,
        wide_precise=part + held + losses(hot + 2 * (all_count - hot)),
        wide_nonfire=part + held + losses(all_count - hot),
        wide_deal=part + held + losses(deal / 100),
        wide_rivals=part + held + losses((utility & premium[:, None, :]).sum(2)),
        wide_combo=old + part + held + broad,
    )
    d["wide_positive"] = part + attach(armed.sum(1) == 1) + losses(positive.sum(2))
    verify(g, d, contact, utility)
    d["bridge"] = old
    return d


def verify(g, history, contacts, broad):
    """Reconstruct with an independent round stream. Never use current hits."""
    premium = g["premium"]
    died = g["log"][5]
    code = g["code"]
    phase = g["phase"]
    sign = np.r_[np.ones(5), -np.ones(5)]
    attack = broad.sum(2)
    wound = contacts.sum(1) == 1
    check = []
    for r in range(len(phase)):
        if r == 0 or code[r] != code[r - 1] or phase[r] != phase[r - 1]:
            prior = []
        val = 0.0
        if prior:
            assert g["rr"][r] == 1 + g["rr"][prior[-1]]
            last = prior[-2:]
            earlier = prior[-4:]
            cost = (premium[last] & died[last]).sum(0)
            off = attack[last].sum(0).astype(float)
            inc = wound[earlier].sum(0).astype(float)
            for ix in (slice(None, 5), slice(5, None)):
                off[ix] -= off[ix].mean()
                inc[ix] -= inc[ix].mean()
            val = (0.06 * (cost @ sign) - 0.08 * ((off * died[prior[-1]]) @ sign)) / (6 + len(last))
            val += 0.08 * ((inc * premium[r]) @ sign) / (6 + len(earlier))
        check.append(val)
        prior.append(r)
    np.testing.assert_allclose(check, history["out_incl"], atol=1e-10)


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
    body0 = np.c_[body, trends]
    current = np.c_[body0, 10 * d["bridge"]]
    results = {}
    wide = [k for k in d if k.startswith("wide_")]

    def ridge(x, y, mask, penalty=4):
        a = x[mask]
        reg = np.eye(a.shape[1]) * penalty
        reg[0, 0] = 0
        return np.linalg.solve(a.T @ a + reg, a.T @ y[mask])

    audit = []
    for train, test in zip(*z["flags"][s], strict=True):
        if not test.any():
            continue
        use = train[first]
        hold = test[first]
        assert np.array_equal(use[inv], train) and np.array_equal(hold[inv], test)
        assert not np.intersect1d(g["frame"].series[train], g["frame"].series[test]).size

        def record(name, p, hold=hold):
            if name not in results:
                results[name] = np.full(len(m), np.nan)
            results[name][hold] = p[hold]

        base = current @ ridge(current, y, use)
        for key in (
            "joint",
            "wrong",
            "lag",
            "all_wrong1",
            "roles",
            "no_single",
            "no_breadth",
            "cost",
            "previous",
            "same",
            "lag_hot",
            "lag_owner",
            "lag_single",
            "swap_in1",
            "swap_out1",
        ):
            x = np.c_[current, 10 * d[key]]
            q = x @ ridge(x, y, use) - base
            record("fitted" if key == "joint" else "fit_" + key, q)
        for name, keys in dict(
            split=("cost", "single", "breadth"), pair=("roles", "cost"), both=("single", "breadth")
        ).items():
            x = np.c_[current, 10 * np.column_stack([d[k] for k in keys])]
            record(name, x @ ridge(x, y, use) - base)
        for name, v in dict(clean=d["joint"], clean_roles=d["roles"], clean_cost=d["cost"]).items():
            ex = current @ ridge(current, v, use)
            record("expected_" + name, ex)
            record(name, v - ex)
        for tag, select in dict(early=m <= 12, balance=abs(buy) < 0.2, general=np.ones(len(m), bool)).items():
            x = np.c_[current, 10 * d["joint"]]
            k = 10 * ridge(x, y, use & select)[-1]
            factor = np.clip(k, 0, 2)
            record("scaled_" + tag, d["joint"] * factor)
            if tag == "early":
                audit.append((hold.sum(), k))
                protect = ~g["critical"][first]
                for control in (
                    *wide,
                    "wrong",
                    "wrong2",
                    "wrong3",
                    "wrong4",
                    "all_wrong1",
                    "cost",
                    "roles",
                    "swap_in1",
                    "swap_out1",
                    "lag",
                    "lag_owner",
                    "lag_hot",
                    "lag_single",
                    "distant",
                    "no_single",
                    "no_breadth",
                    "previous",
                    "same",
                    "order",
                    "out_damage",
                    "out_kills",
                    "score_cost",
                    "wrong_cost",
                    "in_any",
                    "in_multi",
                    "raw_previous",
                    "out_incl",
                    "in_incl",
                ):
                    q = d[control]
                    if control not in wide:
                        record("locked_" + control, q * factor)
                    alt = 10 * ridge(np.c_[current, 10 * q], y, use & select)[-1]
                    adjustment = q * np.clip(alt, 0, 2)
                    record("scaled_" + control, adjustment)
                    if control in wide:
                        record("protect_" + control, (adjustment - adjustment[use & select].mean()) * protect)
                for k2 in (0.5, 1.0, 1.5, 2.0):
                    record("scale_" + str(k2), d["joint"] * k2)
                record("price", np.full(len(m), factor))
                # Center using legal training rounds, never held means.
                wide_scale = 10 * ridge(np.c_[current, 10 * d["out_incl"]], y, use & select)[-1]
                broad = d["out_incl"] * np.clip(wide_scale, 0, 2)
                for key, effect in dict(inclusive=broad, gun=d["joint"] * factor).items():
                    trainmean = effect[use & select].mean()
                    clean = effect - trainmean
                    record(key + "_center", clean)
                    record(key + "_discount", 0.75 * clean)
                    record(key + "_half", 0.5 * clean)
                    record(key + "_protect", clean * (~g["critical"][first]))
                    record(key + "_gated", effect * (~g["critical"][first]))
                    record(key + "_prefix", clean * (m <= 18))
                    record(key + "_calm", effect * (np.abs(score) < 8))
                    record(key + "_late", effect * (m > 12))
                    record(key + "_fixed", np.clip(effect, -0.04, 0.04))
                    record(key + "_flat", effect * 0.75)
                    record(key + "_prior", np.full(len(m), trainmean))
                for tag2 in ("out_incl", "wide_lag", "wide_swap1", "wide_no_single"):
                    v = d[tag2]
                    b = np.c_[current, 10 * v]
                    record(tag2 + "_price", b @ ridge(b, y, use) - base)
                record("positive_protect", results["protect_wide_positive"])
                record("wide_price", np.full(len(m), np.clip(wide_scale, 0, 2)))
                residual = broad - broad[use & select].mean()
                record("protect_open", residual * protect * (m > 1) * (m != 13))
                record("protect_balanced", residual * protect * (abs(buy) < 0.2))
                record("protect_general", residual * protect * 0.75)
                record("protect_reduced", residual * protect * 0.5)
                record("protect_half", residual * protect * (m <= 12))
                record("protect_tail", residual * protect * (m > 12))
                record("protect_flat", residual * protect * (abs(score) < 7))
                record("protect_capped", np.clip(residual, -0.04, 0.04) * protect)
                record("protect_side", np.full(len(m), -broad[use & select].mean()) * protect)
                for tag, factor0 in dict(one=1.0, two=2.0).items():
                    raw0 = d["out_incl"] * factor0
                    record("protect_" + tag, (raw0 - raw0[use & select].mean()) * protect)
                for tag, mask in dict(full=use, steady=use & (abs(buy) < 0.2), second=use & (m > 12)).items():
                    x = np.c_[current, 10 * d["out_incl"]]
                    coef = np.clip(10 * ridge(x, y, mask)[-1], 0, 2)
                    q0 = coef * d["out_incl"]
                    record("protect_fit_" + tag, (q0 - q0[mask].mean()) * protect)
                for control in ("wide_swap1", "wide_out1", "wide_lag", "wide_in", "wide_no_single", "wide_role"):
                    fixed = np.clip(wide_scale, 0, 2) * d[control]
                    record("fixed_" + control, (fixed - fixed[use & select].mean()) * protect)
    np.testing.assert_allclose(results["scaled_early"], d["joint"] * results["price"], equal_nan=True)
    np.testing.assert_allclose(results["scaled_out_incl"], d["out_incl"] * results["wide_price"], equal_nan=True)
    g["audit"] = np.array(audit)
    return results


def score(g, z, s, d, policy):
    ix = z["flags"][s][1].any(0)
    r = g["r"][ix]
    inv = g["idx"][ix]
    flow = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
    p = load(f"beechblend-{s}-{policy}", r, "simple")[0]

    def apply(p, q):
        return np.clip(p + 4 * p * (1 - p) * q[inv], flow[:, 3], 1 - flow[:, 2])

    out = {k: apply(p, v) for k, v in d.items() if k not in ("bridge", "price", "wide_price")}
    out["simple"] = p
    for name, source, key in (
        ("spruce", "spruceblend", "center"),
        ("parent", "beechblend", "routes"),
        ("inventory", "beechblend", "economy"),
        ("maple", "mapleblend", "both"),
    ):
        base = load(f"{source}-{s}-{policy}", r, key)[0]
        out[name] = base
        out[name + "_scored"] = apply(base, d["scaled_early"])
    return out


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


def report(rows, g, s, policy, ix, b):
    f = g["frame"].iloc[ix].reset_index(drop=True)
    y = g["y"][ix]
    inv = g["idx"][ix]
    price = g["audit"]
    start = g["first"][inv] == np.flatnonzero(ix)
    full = g["live"][ix].sum(1) == 10
    rr = g["rd"][ix]
    premium = team(g["premium"]).sum(2)[inv]
    balance = abs(total(g["gear0"])[inv]) <= 5000
    tail = (rr >= 19) & (rr <= 24)
    p = b["simple"]
    masks = dict(
        all=rr > 0,
        opening=start,
        first_half=rr <= 12,
        prefix=rr <= 14,
        second=(rr >= 13) & (rr <= 24),
        late=tail,
        early=(rr <= 6),
        front=(rr > 6) & (rr <= 12),
        full=full,
        loss=~full,
        close=abs(p - 0.5) < 0.10,
        balanced=balance,
        unequal=~balance,
        plenty=premium.min(1) >= 3,
        low=premium.min(1) < 3,
        short=g["clock"][ix] <= 25,
        long=g["clock"][ix] > 25,
        clinch=g["critical"][ix],
        steady=~g["critical"][ix],
    )
    if s == "strict" and policy == "clock":
        for key in sorted(f["map"].unique()):
            masks["omit_" + key] = f["map"].to_numpy() != key
    for scope, m in masks.items():
        if (s != "strict" or policy == "review") and scope not in (
            "all",
            "opening",
            "first_half",
            "second",
            "balanced",
            "unequal",
            "early",
            "late",
        ):
            continue
        selected = [
            "positive_protect",
            "scaled_out_incl",
            "inclusive_center",
            "inclusive_protect",
            "joint",
            "scaled_early",
            "scaled_general",
            "fitted",
            "scaled_wrong",
            "scaled_lag",
        ]
        if scope == "all":
            selected += [
                "roles",
                "breadth",
                "single",
                "cost",
                "clean",
                "split",
                "expected_clean",
                "scaled_no_single",
                "scaled_no_breadth",
                "scaled_previous",
                "scaled_same",
                "scaled_order",
                "scale_2.0",
                "heavy",
                "reverse",
            ]
            if s == "strict" and policy == "clock":
                selected += [
                    "gun_protect",
                    "inclusive_discount",
                    "inclusive_half",
                    "inclusive_gated",
                    "early" if "early" in b else "distant",
                    "span1",
                    "span3",
                    "span6",
                    "clean_roles",
                    "clean_cost",
                    "scale_1.0",
                    "scale_1.5",
                    "scale_2.0",
                ]
        tests = [("simple", k) for k in selected]
        if scope == "all" or (s == "strict" and scope == "opening"):
            tests.extend(
                (k, "scaled_early")
                for k in (
                    "scaled_wrong",
                    "scaled_lag",
                    "scaled_cost",
                    "scaled_roles",
                    "scaled_no_single",
                    "scaled_no_breadth",
                    "scaled_previous",
                    "scaled_same",
                    "scaled_order",
                    "locked_wrong",
                    "joint",
                )
            )
        if scope == "all" or (s == "strict" and scope == "opening"):
            tests.extend(
                (k, "scaled_out_incl")
                for k in (
                    "scaled_early",
                    "scaled_wide_swap1",
                    "scaled_wide_lag",
                    "scaled_wide_no_single",
                    "scaled_wide_before",
                    "scaled_wide_now",
                    "scaled_wide_out1",
                    "inclusive_center",
                    "inclusive_protect",
                )
            )
        if scope == "all" and s == "strict":
            tests.extend((k, "scaled_out_incl") for k in b if k.startswith("scaled_wide_"))
            tests.extend(
                (k, "scaled_early")
                for k in b
                if k.startswith(("locked_", "scaled_")) and not k.startswith("scaled_wide_") and k != "scaled_early"
            )
            tests.extend((k, "scaled_early") for k in ("fitted", "split", "heavy", "scale_2.0"))
            tests.extend((k, k + "_scored") for k in ("spruce", "parent", "inventory", "maple"))
        if scope in ("all", "first_half", "opening", "second"):
            tests.extend(
                (k, "inclusive_protect")
                for k in (
                    "protect_wide_swap1",
                    "protect_wide_lag",
                    "protect_wide_no_single",
                    "protect_wide_before",
                    "protect_wide_now",
                    "protect_wide_out1",
                    "inclusive_center",
                    "gun_protect",
                    "protect_general",
                    "protect_fit_full",
                )
            )
        if scope == "all":
            tests.extend((k, "inclusive_protect") for k in b if k.startswith(("protect_", "fixed_")) and s == "strict")
            tests.extend(
                ("simple", k)
                for k in (
                    "gun_protect",
                    "protect_side",
                    "protect_general",
                    "protect_fit_full",
                    "protect_capped",
                    "protect_open",
                    "protect_reduced",
                )
            )
        tests = list(dict.fromkeys(tests))
        terms = {k for pair in tests for k in pair}
        frame = f.iloc[m]
        w = weights(frame) if policy == "review" else np.ones(len(frame))
        evaluate(rows, s, policy, scope, frame, y[m], {k: b[k][m] for k in terms}, tests, w)
    rows.append(
        dict(
            split=s,
            policy=policy,
            task="price",
            scope="all",
            model="scaled_early",
            n=price[:, 0].sum(),
            mean=np.average(price[:, 1].clip(0, 2), weights=price[:, 0]),
            base_mean=np.average(price[:, 1], weights=price[:, 0]),
            low=np.min(price[:, 1]),
            high=np.max(price[:, 1]),
        )
    )


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    g = roster_history(z)
    raw = pooled(g)
    rows = []
    for s in z["flags"]:
        ix = z["flags"][s][1].any(0)
        r = g["r"][ix]
        d = {**raw, **fit(g, z, raw, s)}
        for policy in ("clock", "review"):
            b = score(g, z, s, d, policy)
            assert all(v.shape == r.shape and np.all((v >= 0) & (v <= 1)) for v in b.values())
            tmp = OUT / f"alderbuy-{s}-{policy}-part-local.npz"
            np.savez(tmp, r=r, **b)
            tmp.replace(OUT / f"alderbuy-{s}-{policy}-local.npz")
            report(rows, g, s, policy, ix, b)
    table = pd.DataFrame(rows)
    for field in ("n", "rounds", "demos", "series", "changed", "changed_rounds", "up", "demo_up"):
        table[field] = table[field].astype("Int64")
    table.to_csv(OUT / "alderbuy.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
