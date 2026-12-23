"""Wulfenite. Does the value of losing gear depend on what remains?

Exploratory spectator analysis on Vanadinite's 1,584 development
forecasts. The shooter missed 1..16 ticks after a kill, has a teammate
and a projected opening to a priority rival. Target shooter-side round
win. Price on 6,936 broader post-kill misses, before fold exclusions.
Fit a logit from each current state. Average its evaluations after each
possible combination of shooter and rival deaths using Mimetite Light
forecasts through the next 64 ticks or round end. Remove only those
players, holding everyone else and the clock fixed. Predictive only.
This approximation can count danger twice. No causal or perception
claims. No future test data as model inputs.

Transfer reproduces Vanadinite's Cover inputs at ridge 80. These include
a linear equipment difference alongside count and HP differences,
relative counts and HP, elapsed time and route-based site access.
Weak changes only the ridge penalty to 20. Gear80 and Gear respectively add log((own surviving
gear + 225)/(other surviving gear + 225)) with ridge 80 and 20. Gear
is the pilot design. Use demo current_equip_value at the last pose
through the miss, up to 8 ticks earlier, excluding all deaths through
the miss. This includes gear beyond the active gun. No bank balances,
purchase intent, pickups or future transfers inferred. Smoothing and
ridge strength were explored in development.

Direct scores the current state only. Move and Combat add broad
Petedunnite inputs directly to Gear at ridge 120. Local prices Gear
on only the narrower clocks. Outside uses only the rest. First_train
uses the first broad forecast in each round. Other refits use ridge
20 unless labelled. Cash45, Cash900 and Cash4500 change the smoothing
amount. Health and Count substitute team HP/100 and surviving counts
using a 0.05 offset. Mean uses average gear per live player. Share uses
gear difference divided by total plus 450. Copy adds another linear
gear difference. Only omits the linear equipment difference. No_gear
omits both price inputs but retains the same survival forecast.
Balance adds the log total of gear to the original linear model.
Clock and Air drop sites or substitute straight distances. Old reads
the previous pose's equipment if available, keeping current deaths.
Delay uses Mimetite's older cue prices for survival. Chain skips first
exchange branches. Swap interchanges the two death probabilities.

Fixed controls keep Gear's fitted coefficients and survival forecast.
Frozen holds both gear terms unchanged on losses. Frozen_log freezes
only the log term. Even removes each side's mean gear on a loss.
Wrong rotates the removed player on each side when possible. Wrong_gear
rotates just the gear removed. Wrong_log replaces only the log feature.
Match rotates to a similar HP and equipment player. Without an
alternative for a rival keep that rival. Individual substitutions use
the same count of deaths. Smoothing also handles no surviving enemies.

Strict excludes both teams, tournament and map. Teams allows map.
Maps excludes map alone. First takes the earliest clock per round.
Peer requires another available rival. Low means at least one side
averages under 2,000 per survivor, high means both average at least
3,000. Remaining observations are mid. Both_low and One_low split Low
by whether both sides or just one meet that threshold. The Contrast
panel compares the Brier gain in Low to that in High with shared series
resamples. Positive Brier differences favor the second design. Fixed forecasts with 10,000 whole-series bootstrap
draws and no multiplicity adjustment. Calibration and alerts compare
forecast and observed rates. First crossing per round then highest
probability. Median seconds until round end on correct calls only.
Examples selected after scoring.
"""

import numpy as np
import pandas as pd
import vanadinitecue16 as va
from vanadinitecue16 import ad, development, e, g, m, mi, p, py


def sums(geo, live, attr=7):
    values = geo["x"][:, :, attr] * live
    total = values.reshape(len(live), 2, 5).sum(2)
    return np.where((geo["actor"] >= 5)[:, None], total[:, ::-1], total)


def ratio(q, smoothing=225):
    return np.log((q[:, 0] + smoothing) / (q[:, 1] + smoothing))


def inputs(geo, live):
    core = py.features(geo, live)["cover"]
    q = sums(geo, live)
    assert (q >= 0).all()
    np.testing.assert_allclose(core[:, 3], (q[:, 0] - q[:, 1]) / 4500, atol=1.0e-6)
    sizes = live.reshape(len(live), 2, 5).sum(2)
    counts = np.where((geo["actor"] >= 5)[:, None], sizes[:, ::-1], sizes)
    health = sums(geo, live, 5)
    gear = ratio(q)
    np.testing.assert_allclose(gear, ratio(q / 4500, 0.05), atol=1.0e-6)
    old = sums(dict(geo, x=geo["past"]), live)
    lag = core.copy()
    lag[:, 3] = (old[:, 0] - old[:, 1]) / 4500
    no = np.delete(core, 3, axis=1)
    aux = dict(
        mean=ratio(q / counts.clip(1)),
        health=ratio(health, 5),
        count=ratio(counts, 0.05),
        share=(q[:, 0] - q[:, 1]) / (q.sum(1) + 450),
        copy=core[:, 3],
        balance=np.log(q.sum(1) + 450),
    )
    for offset in (45, 900, 4500):
        aux[f"cash{offset}"] = ratio(q, offset)
    return dict(
        transfer=core,
        gear=np.c_[core, gear],
        only=np.c_[no, gear],
        no_gear=no,
        clock=np.c_[core[:, :9], gear],
        air=np.c_[py.features(geo, live, "air")["cover"], gear],
        old=np.c_[lag, ratio(old)],
        **{k: np.c_[core, v] for k, v in aux.items()},
    )


def profile(sub, a, v):
    bank = {}
    for toggle in ((), (a,), (v,), (a, v)):
        live = sub["active"].copy()
        for u in toggle:
            live[np.arange(len(u)), u] = False
        for k, z in inputs(sub, live).items():
            bank.setdefault(k, []).append(z)
    return {k: np.stack(v, 1) for k, v in bank.items()}


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    models = inputs(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profile(sub, b["actor"], b["priority"])
    for key, v in banks.items():
        np.testing.assert_allclose(models[key][i], v[:, 0])
    a = va.alternatives(sub, b)
    wrong = profile(sub, *a["wrong"])["gear"]
    match = profile(sub, *a["match"])["gear"]
    gear = banks["gear"]
    q = sums(sub, sub["active"])
    count = np.column_stack([b["valid"].sum(1), (sub["active"] & ~b["valid"]).sum(1)])
    assert (count > 0).all()
    mean = q / count
    even = q[:, None, :] - mean[:, None, :] * (py.FLAGS / 4)
    np.testing.assert_allclose(even[:, 0], q)
    probes = dict(wrong=wrong, match=match)
    for name in ("frozen", "frozen_log", "wrong_gear", "wrong_log", "even"):
        z = gear.copy()
        if name == "even":
            z[:, :, 3] = (even[:, :, 0] - even[:, :, 1]) / 4500
            z[:, :, -1] = ratio(even.reshape(-1, 2)).reshape(len(i), 4)
        else:
            cols = [-1] if name.endswith("_log") else [3, -1]
            src = wrong if name.startswith("wrong") else gear[:, :1]
            z[:, :, cols] = src[:, :, cols]
        probes[name] = z
    for z in probes.values():
        np.testing.assert_allclose(z[:, 0], gear[:, 0], atol=1.0e-6)
    sub.update(count=count, mean=mean, q=q)
    return models, banks, probes, sub


def price(z, train, y, penalty):
    x, st = m.transform(z, train)
    c = m.logistic(x, y[train], penalty=penalty)

    def score(raw):
        return m.expit(st(raw.reshape(-1, raw.shape[-1])) @ c).reshape(raw.shape[:-1])

    return score


def fit(base, b, arms, w, extra, terms, models, banks, probes, cv):
    i = b["ix"]
    y = base["y"][:, 4]
    np.testing.assert_array_equal(y[i], b["outcome"][:, 2])
    local = np.zeros(len(y), bool)
    local[i] = True
    first = np.zeros(len(y), bool)
    first[e.first(base, np.arange(len(y)))] = True
    scores = {}
    forecast = np.full((len(i), 4), np.nan)
    branches = np.full_like(forecast, np.nan)
    raw = models["gear"]
    for train, test in zip(*cv, strict=True):
        tr, te = train[i], test[i]
        if not te.any():
            continue
        assert not (train & test).any() and not np.isin(base["r"][train], b["r"][te]).any()
        law, _, _, _, observed, prob = py.forecast(b, w, arms, extra["light"], terms, tr, te)
        states = law["light"]
        forecast[te] = states

        def store(name, value, te=te):
            scores.setdefault(name, np.full(len(i), np.nan))[te] = value

        def relay(name, val, dist=states, store=store):
            store(name, (val * dist).sum(1))

        for key, z in models.items():
            penalties = {key: 20}
            if key == "transfer":
                penalties = dict(transfer=80, weak=20)
            if key == "gear":
                penalties.update(gear80=80, gear5=5, gear160=160)
            for name, strength in penalties.items():
                estimator = price(z, train, y, strength)
                val = estimator(banks[key][te])
                relay(name, val)
                if key in ("gear", "transfer"):
                    store(name + "_direct", val[:, 0])
                if name == "gear":
                    branches[te] = val
                    for label, profile in probes.items():
                        relay(label, estimator(profile[te]))
                    relay("chain", val, law["chain"])
                    relay("swap", val, states[:, [0, 2, 1, 3]])
                    lag = va.survival_control(b, extra["delayed"], terms, tr, te, prob, observed)
                    relay("delay", val, lag)
        for name, mask in (("local", local), ("outside", ~local), ("first_train", first)):
            for tag, src in ((name, "gear"), (name + "_weak", "transfer")):
                estimator = price(models[src], train & mask, y, 20)
                relay(tag, estimator(banks[src][te]))
        for key in ("combat", "move"):
            z = np.c_[raw, base["forms"][key]]
            store(key, price(z, train, y, 120)(z[i[te]]))
    for v in [*scores.values(), forecast, branches]:
        assert ((v >= 0) & (v <= 1)).all()
    np.testing.assert_allclose(forecast.sum(1), 1)
    np.testing.assert_allclose(scores["gear"], (forecast * branches).sum(1))
    return scores, forecast, branches


def remaining(b):
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        key = f["r"] * 10**7 + f["tick"]
        at = b["r"] * 10**7 + b["t"]
        ix = np.searchsorted(key, at, side="right") - 1
        np.testing.assert_array_equal(f["r"][ix], b["r"])
        lag = f["remaining"][ix] + key[ix] - at
    assert (lag >= 0).all()
    return lag / 64


def replay(b, sub, pred, state, price, lead, j, tag):
    row = b["frame"].iloc[j]
    shooter = b["actor"][j]
    rival = b["priority"][j]
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "seconds left",
        round(float(lead[j]), 2),
        "player",
        g.slot(shooter),
        g.slot(rival),
        "value",
        sub["x"][j, [shooter, rival], 7],
        "own other count",
        sub["count"][j],
        "own other gear",
        sub["q"][j],
        "outcome",
        b["outcome"][j],
        "state",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "transfer weak gear80 direct gear",
        np.round([pred[k][j] for k in ("transfer", "weak", "gear80", "gear_direct", "gear")], 4),
        flush=True,
    )


def contrast(rows, b, loss, level, scope, idx):
    """Paired series resampling preserves the low/high covariance."""
    frame = b["frame"].iloc[idx]
    group = np.unique(frame.series.to_numpy(), return_inverse=True)[1]
    n = int(group.max() + 1)
    draws = np.random.default_rng(3827).multinomial(n, np.full(n, 1 / n), 10000)
    for name in ("transfer", "weak", "gear_direct"):
        gain = loss[name][idx, 0] - loss["gear"][idx, 0]
        observed = []
        estimates = []
        for select in (level[idx] < 2000, level[idx] >= 3000):
            count = np.bincount(group[select], minlength=n)
            value = np.bincount(group[select], weights=gain[select], minlength=n)
            assert (draws @ count > 0).all()
            estimates.append((draws @ value) / (draws @ count))
            observed.append(gain[select].mean())
        lo, hi = np.quantile(estimates[0] - estimates[1], [0.025, 0.975])
        rows.append(
            dict(
                panel="contrast",
                split="strict",
                scope=scope,
                design=name + "_vs_gear",
                endpoint="low_minus_high",
                n=((level[idx] < 2000) | (level[idx] >= 3000)).sum(),
                one=observed[0],
                two=observed[1],
                difference=observed[0] - observed[1],
                series_n=n,
                series_low=lo,
                series_high=hi,
            )
        )


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {name: ((v - win) ** 2)[:, None] for name, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    level = sub["mean"].min(1)
    scopes = dict(all=ids, first=first, low=ids[level < 2000], high=ids[level >= 3000])
    if split == "strict":
        assert abs(loss["transfer"].mean() - 0.152706) < 1.0e-6
        assert abs(loss["weak"].mean() - 0.152136) < 1.0e-6
        assert abs(loss["gear80"].mean() - 0.150787) < 1.0e-6
        assert abs(loss["gear"].mean() - 0.149876) < 1.0e-6
        contrast(rows, b, loss, level, "all", ids)
        contrast(rows, b, loss, level, "first", first)
        high_side = sub["mean"].max(1)
        scopes.update(
            mid=ids[(level >= 2000) & (level < 3000)],
            peer=ids[b["other_available"]],
            both_low=ids[high_side < 2000],
            one_low=ids[(level < 2000) & (high_side >= 2000)],
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            cheap_own=ids[sub["mean"][:, 0] < 2000],
            cheap_other=ids[sub["mean"][:, 1] < 2000],
            first_low=first[level[first] < 2000],
            first_high=first[level[first] >= 3000],
        )
    for scope, idx in scopes.items():
        keys = ("transfer", "weak", "gear80", "gear_direct", "wrong", "wrong_gear", "frozen_log", "even", "chain")
        if scope in ("all", "first"):
            keys = [k for k in pred if k != "gear"]
        pairs = [(k, "gear") for k in keys]
        pairs += [("transfer", "weak"), ("transfer", "gear80"), ("weak_direct", "gear_direct")]
        if scope in ("all", "first"):
            pairs += [(k + "_weak", k) for k in ("outside", "local", "first_train")]
            pairs += [
                ("transfer_direct", "transfer"),
                ("weak_direct", "weak"),
                ("gear80_direct", "gear80"),
                ("no_gear", "weak"),
                ("no_gear", "only"),
                ("transfer_direct", "gear80_direct"),
            ]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    split=split,
                    scope=scope,
                    design="gear",
                    endpoint="win",
                    n=len(idx),
                    one=pred["gear"][idx].mean(),
                    two=win[idx].mean(),
                    count=win[idx].sum(),
                    own_mean=sub["mean"][idx, 0].mean(),
                    other_mean=sub["mean"][idx, 1].mean(),
                )
            )
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    lead = remaining(b)
    for key in ("transfer", "weak", "gear80", "gear_direct", "gear"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            mask = (v >= lo) & (v < hi)
            if mask.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        threshold=lo,
                        n=mask.sum(),
                        one=v[mask].mean(),
                        two=win[mask].mean(),
                    )
                )
        for tag, val, target in (("win", v, win), ("loss", 1 - v, 1 - win)):
            idx = e.first_crossing(b, val, 0.8)
            ok = target[idx] > 0
            if not len(idx):
                continue
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=tag,
                    threshold=0.8,
                    n=len(idx),
                    one=val[idx].mean(),
                    two=ok.mean(),
                    count=ok.sum(),
                    rounds=len(first),
                    median_s=np.median(lead[idx[ok]]) if ok.any() else np.nan,
                )
            )
            if key == "gear":
                for label, mask in (("hit", ok), ("miss", ~ok)):
                    q = idx[mask]
                    if len(q):
                        effect = v - pred["weak"]
                        j = q[np.argmax(effect[q] if tag == "win" else -effect[q])]
                        replay(b, sub, pred, state, price, lead, j, tag + " " + label)
    for key in ("transfer", "weak", "wrong_gear", "gear_direct", "chain"):
        diff = np.abs(pred[key] - pred["gear"])
        rows.append(
            dict(
                panel="change",
                split=split,
                scope="all",
                design=key,
                endpoint="win",
                n=len(ids),
                one=diff.mean(),
                two=diff.max(),
                count=(diff >= 0.05).sum(),
            )
        )
    for tag, delta in (
        ("biggest gear", pred["gear"] - pred["weak"]),
        ("biggest loss", pred["gear"] - pred["gear_direct"]),
    ):
        replay(b, sub, pred, state, price, lead, np.argmax(np.abs(delta)), tag)


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, probes, sub = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = fit(base, b, arms, w, extra, branch["full"], models, banks, probes, cv)
        report(rows, b, sub, split, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "wulfenitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
