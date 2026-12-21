"""Sumac. Conditional calibration of preplant T-win forecasts.

Use Alderblend Both as the input. For each pause, B is the first available
forecast in its round, A the first since the current survivor set appeared
and P the last observed one. Survival is sampled every five seconds. A is
not a forecast at the exact death tick. At a new round B=A=P=p. Treat all
shifts below as probability offsets before multiplying by 4p(1-p). Clip
to the existing Yarn bounds. The review and clock policies never share
forecasts. No model or residual is trained from other held series.

Live uses .30 (A-p) + .15 (B-.5). Paced increases the first coefficient
near a new roster, increases the second later in the round, and adds
.10 (P-p) at a roster change. Authority adds .015 if either side has
lost anyone. Wide adds .25 times Alderblend Both minus Beechblend
Simple to Authority inside the 4p(1-p) factor. All four rules use no
labels or optimization at application time. Online is an alternative
correcting for mean forecast error in earlier completed rounds of the
same demo and side block.
This is the only new family depending on actual prior-round outcomes.

After scoring, decompose each forecast's squared error into the error
of its retrospective round mean (center) and the average within-round
squared departure (variation). These round means never enter forecasts.
Stable_abs measures the mean unsigned update with an unchanged roster,
and new_signed the signed update favoring the side that kept all its
survivors when exactly one opponent was lost since the last pause.
These two update statistics condition on the indicated pauses using
the full-panel weights.

After observing Wide reduce within-round variance while weakening the
round-mean score, test adding .015, .03, .045 and .06 times (p-.5) to
Wide inside the scaling factor. Rescue and its sensitivities further
omit the step adjustment at roster changes. Rescue uses .015, selected
post hoc on development for these diagnostics.

Exploratory development study after a screen of roughly 160 variants of
strength, phase, history, roster stability and bias. In particular,
Authority follows inspection of phase-specific errors and transfer.
The four refits overlap and are not independent replication. Whole-series
percentile intervals hold forecasts fixed, omitting refitting and all
selection uncertainty. Positive gains mean less error. ECE uses fixed
equal-width bins, so improvement can reflect movement between bins.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from tidetail16 import intervals


def stream(frame, live):
    n = len(frame)
    group = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    first = np.unique(group, return_index=True)[1]
    lo = first[group]
    prior = np.maximum(lo, np.arange(n) - 1)
    sec = frame.seconds.to_numpy()
    assert (np.diff(group) >= 0).all()
    assert (sec[prior[lo != np.arange(n)]] < sec[lo != np.arange(n)]).all()
    assert (live <= live[prior]).all()
    changed = np.any(live != live[prior], 1)
    start = np.maximum.accumulate(np.arange(n) * ((np.arange(n) == lo) | changed))
    np.testing.assert_array_equal(live[start], live)
    previous = prior[start]
    age = sec - sec[start]
    thin = live.sum(1) < 10
    loss = (live[prior] & ~live).reshape(n, 2, 5).sum(2)
    return dict(
        loss=loss,
        first=first,
        group=group,
        lo=lo,
        prior=prior,
        start=start,
        changed=changed,
        age=age,
        thin=thin,
        sec=sec,
        previous=previous,
    )


def learned(frame, p, y, z):
    """Only within-demo *completed* rounds. No updates within a round."""
    first = z["first"]
    group = z["group"]
    rd = frame["round"].to_numpy()[first]
    block = np.where(rd <= 24, (rd - 1) // 12, 2 + (rd - 25) // 3)
    dm = frame.groupby(["series", "demo"], sort=False).ngroup().to_numpy()[first]
    # Each earlier completed round gets one vote even if long.
    cnt = np.bincount(group)
    err = np.bincount(group, y - p) / cnt
    conf = np.bincount(group, (y - p) * (p - 0.5)) / cnt
    all_ = np.zeros(len(rd))
    slope = np.zeros_like(all_)
    same = np.zeros_like(all_)
    for i in range(len(rd)):
        past = np.flatnonzero((dm[:i] == dm[i]) & (rd[:i] < rd[i]))
        local = past[block[past] == block[i]]
        same[i] = err[local].sum() / (12 + len(local))
        all_[i] = err[past].sum() / (12 + len(past))
        slope[i] = conf[past].sum() / (12 + len(past))
    return dict(
        online=0.4 * same[group],
        pooled=0.4 * all_[group],
        counter=-0.4 * same[group],
        slope=2 * slope[group] * (p - 0.5),
    )


def shifts(z, p, simple):
    """Unscaled adjustments. All use the input forecast, no recursion."""
    A = p[z["start"]]
    B = p[z["lo"]]
    P = p[z["prior"]]
    D = p[z["previous"]]
    changed = z["changed"]
    step = 0.1 * (P - p) * changed
    a = 0.30 + 0.15 * np.tanh((20 - z["age"]) / 10)
    b = 0.15 + 0.10 * np.tanh((z["sec"] - 45) / 30)
    bias = 0.015 * z["thin"]
    pause = 0.3 * (A - p)
    start = 0.15 * (B - 0.5)
    live = pause + start
    paced = a * (A - p) + b * (B - 0.5) + step
    rule = paced + bias
    wide = rule + 0.25 * (p - simple)
    return dict(
        wide_15=wide + 0.015 * (p - 0.5),
        wide_30=wide + 0.03 * (p - 0.5),
        wide_45=wide + 0.045 * (p - 0.5),
        wide_60=wide + 0.06 * (p - 0.5),
        rescue=wide - step + 0.015 * (p - 0.5),
        rescue_0=wide - step,
        rescue_30=wide - step + 0.03 * (p - 0.5),
        rescue_45=wide - step + 0.045 * (p - 0.5),
        now=0.12 * (p - 0.5),
        pause=pause,
        start=start,
        live=live,
        previous=0.2 * (P - p),
        shrink=0.12 * (0.5 - p),
        phase=b * (B - 0.5),
        step=step,
        entry=a * (A - p),
        dead=bias,
        paced=paced,
        authority=rule,
        no_entry=b * (B - 0.5) + step + bias,
        no_first=a * (A - p) + step + bias,
        no_step=rule - step,
        slow_entry=live + step + bias,
        faster_late=rule + (0.60 - 2 * a) * (A - p),
        earlier=rule + (0.30 - 2 * b) * (B - 0.5),
        opposite=rule - 2 * bias,
        flat=paced + 0.01,
        full=paced + 0.015 * (~z["thin"]),
        lag=rule + a * (P - A),
        before=rule + a * (D - A),
        no_reset=rule + a * (B - A),
        current=rule + b * (p - B),
        reverse=rule - 2 * a * (A - p),
        swap=rule - 2 * b * (B - 0.5),
        delay=paced + 0.01 * (z["sec"] >= 25),
        simple_start=rule + b * (simple[z["lo"]] - B),
        simple_entry=rule + a * (simple[z["start"]] - A),
        expand=rule + 0.10 * (p - simple),
        wide=rule + 0.25 * (p - simple),
        narrow=rule - 0.25 * (p - simple),
        stronger=rule + 0.03 * (p - 0.5),
        soft=rule - 0.03 * (p - 0.5),
    )


def prices(frame, live, p, simple, sharp, mass):
    z = stream(frame, live)
    shift = shifts(z, p, simple)
    y = frame.win.to_numpy()
    learned_offsets = learned(frame, p, y, z)
    shift.update(learned_offsets)
    shift["updated"] = shift["authority"] + shift["online"]
    bank = {key: (p + 4 * p * (1 - p) * v).clip(mass[:, 3], 1 - mass[:, 2]) for key, v in shift.items()}
    np.testing.assert_allclose(bank.pop("now"), sharp)
    bank.update(both=p, sharp=sharp)
    return bank, z


def load(d, h, s, policy):
    with np.load(OUT / f"alderblend-{s}-{policy}-local.npz") as f:
        r, p, simple, sharp = (f[k] for k in ("r", "both", "simple", "sharp"))
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        mass = f["relay_none"] @ LINK
    frame = d.iloc[r].reset_index(drop=True)
    live = h[r, -1, :, 5] > 0
    bank, z = prices(frame, live, p, simple, sharp, mass)
    # Prefix invariance. End each demo at its own middle observed round
    # and keep only the first available pause of that round. Flip labels
    # there. Earlier completed rounds still have exactly the same weight.
    middle = frame.groupby(["series", "demo"])["round"].transform("max").to_numpy() // 2 + 1
    final = frame["round"].to_numpy() == middle
    cut = (frame["round"].to_numpy() < middle) | (final & (z["lo"] == np.arange(len(p))))
    small = frame.copy()
    small.loc[final, "win"] = 1 - frame.win.to_numpy(int)[final]
    test, _ = prices(small[cut].reset_index(drop=True), live[cut], p[cut], simple[cut], sharp[cut], mass[cut])
    for key, t in test.items():
        np.testing.assert_allclose(t, bank[key][cut], rtol=0, atol=1e-12)
    np.savez(OUT / f"sumaccal-{s}-{policy}-local.npz", r=r, **bank)
    return frame, z, bank


def diagnostics(frame, y, w):
    """Resample the entire series, including all repeated forecasts."""
    code = pd.factorize(frame.series)[0]
    n = code.max() + 1
    draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)
    den = draws @ np.bincount(code, w)
    assert (den > 0).all()

    def fit(v):
        e = w * (v - y)
        bins = {}
        for k in [5, 10, 20]:
            b = (v * k).astype(int).clip(0, k - 1)
            bins[f"ece{k}"] = abs(np.bincount(b, e)).sum()
            if k == 10:
                errors = np.bincount(10 * code + b, e, minlength=10 * n).reshape(n, 10)
                boot = abs(draws @ errors).sum(1) / den
        q = v.clip(1e-7, 1 - 1e-7)
        nll = -np.log(np.where(y == 1, q, 1 - q))
        return dict(**bins, prob=w @ v, observed=w @ y, bias=e.sum(), acc=w @ ((v >= 0.5) == y), nll=w @ nll), boot

    return fit


def decomposition(frame, z, bank, w):
    """Retrospective identity; mean forecasts are not available live."""
    group = z["group"]
    count = np.bincount(group)
    y = frame.win.to_numpy()
    prior = z["prior"]
    stable = (~z["changed"]) & (prior != np.arange(len(frame)))
    single = z["loss"].sum(1) == 1
    side = z["loss"][:, 1] - z["loss"][:, 0]
    # All scored pauses within one round have identical weights.
    np.testing.assert_allclose(w, w[z["lo"]], atol=1e-14)
    report = {}
    for key in (
        "both",
        "sharp",
        "live",
        "authority",
        "wide",
        "pause",
        "start",
        "no_step",
        "no_reset",
        "lag",
        "previous",
        "online",
        "paced",
        "expand",
        "narrow",
        "shrink",
        "rescue",
        "rescue_0",
        "rescue_30",
        "rescue_45",
        "wide_15",
        "wide_30",
        "wide_45",
        "wide_60",
    ):
        p = bank[key]
        level = (np.bincount(group, p) / count)[group]
        mean = (level - y) ** 2
        spread = (p - level) ** 2
        np.testing.assert_allclose(w @ (mean + spread), w @ ((p - y) ** 2), rtol=0, atol=1e-12)
        step = p - p[prior]
        report[key] = dict(
            center=mean,
            variation=spread,
            stable_abs=np.average(abs(step[stable]), weights=w[stable]),
            new_signed=np.average((side * step)[single], weights=w[single]),
        )
    names = list(report)[1:]
    sets = {}
    for target in ("center", "variation"):
        diff = np.stack([report["both"][target] - report[k][target] for k in names], 1)
        ci = intervals(frame, w, diff)
        sets[target] = dict(gain=w @ diff, low=ci["series_low"], high=ci["series_high"])
    out = {}
    for j, key in enumerate(names):
        info = {k: report[key][k] for k in ("stable_abs", "new_signed")}
        info.update({"ref_" + k: report["both"][k] for k in ("stable_abs", "new_signed")})
        info.update(n_unchanged=stable.sum(), n_one_loss=single.sum())
        for target, values in sets.items():
            info[target] = w @ report[key][target]
            info["ref_" + target] = w @ report["both"][target]
            info.update({target + "_" + k: v[j] for k, v in values.items()})
        out[key] = info
    return out


def compare(rows, s, policy, frame, z, bank):
    w = weights(frame) if policy == "review" else np.full(len(frame), 1 / len(frame))
    y = frame.win.to_numpy()
    fit = diagnostics(frame, y, w)
    parts = decomposition(frame, z, bank, w)
    losses = {k: (v - y) ** 2 for k, v in bank.items()}
    summary = {k: fit(v) for k, v in bank.items()}
    tests = [("both", k) for k in bank if k != "both"]
    tests.extend(
        (key, "authority")
        for key in (
            "live",
            "paced",
            "sharp",
            "no_entry",
            "no_first",
            "no_step",
            "lag",
            "before",
            "no_reset",
            "current",
            "earlier",
            "faster_late",
            "updated",
            "reverse",
            "swap",
            "simple_entry",
            "simple_start",
            "dead",
            "delay",
            "flat",
            "full",
            "opposite",
        )
    )
    tests.extend((key, "wide") for key in ("authority", "expand", "sharp", "narrow"))
    tests.extend((key, "rescue") for key in ("authority", "wide", "sharp", "rescue_0", "rescue_30"))

    def effects(a, m):
        diff = np.stack([losses[ref] - losses[k] for ref, k in a], 1)
        h = frame.iloc[m]
        wm = weights(h) if policy == "review" else np.full(len(h), 1 / len(h))
        ci = intervals(h, wm, diff[m])
        for j, (ref, k) in enumerate(a):
            b = bank[ref][m]
            q = bank[k][m]
            check = (q >= 0.5) != (b >= 0.5)
            yield dict(
                split=s,
                policy=policy,
                n=m.sum(),
                ref=ref,
                model=k,
                base=wm @ losses[ref][m],
                score=wm @ losses[k][m],
                gain=wm @ diff[m, j],
                flips=check.sum(),
                correct=((q[check] >= 0.5) == y[m][check]).sum(),
                **{key: v[j] for key, v in ci.items()},
            )

    for row in effects(tests, np.ones(len(y), bool)):
        if row["ref"] == "both" and row["model"] in parts:
            row.update(parts[row["model"]])
            np.testing.assert_allclose(row["center_gain"] + row["variation_gain"], row["gain"], atol=1e-12)
        a, ba = summary[row["ref"]]
        b, bb = summary[row["model"]]
        lo, hi = np.quantile(ba - bb, [0.025, 0.975])
        rows.append(
            dict(
                **row,
                scope="all",
                **b,
                **{"ref_" + k: v for k, v in a.items()},
                ece_gain=a["ece10"] - b["ece10"],
                ece_low=lo,
                ece_high=hi,
            )
        )
    if s != "strict":
        return
    fresh = z["lo"] == np.arange(len(frame))
    scopes = dict(
        first=fresh,
        after=~fresh,
        early=z["sec"] <= 25,
        mid=(z["sec"] > 25) & (z["sec"] < 55),
        late=z["sec"] >= 55,
        new=z["changed"],
        stable=~(fresh | z["changed"]),
        recent=(z["age"] <= 20) & (z["age"] > 0),
        sustained=z["age"] > 20,
        down=z["thin"],
        full=~z["thin"],
        close=abs(bank["both"] - 0.5) < 0.1,
        shift=abs(bank["both"] - bank["both"][z["start"]]) >= 0.10,
    )
    for k in frame["map"].unique():
        scopes["on_" + k] = frame["map"].eq(k).to_numpy()
        scopes["off_" + k] = ~scopes["on_" + k]
    subset = [("both", k) for k in ("authority", "wide", "online", "sharp", "paced", "rescue")]
    for key, m in scopes.items():
        if frame.series[m].nunique() < 2:
            continue
        for row in effects(subset, m):
            rows.append(dict(**row, scope=key))


def main():
    d, h = development()[:2]
    rows = []
    for s in SPLITS:
        for policy in ("review", "clock"):
            frame, z, bank = load(d, h, s, policy)
            w = weights(frame) if policy == "review" else np.full(len(frame), 1 / len(frame))
            y = frame.win.to_numpy()
            print(
                s,
                policy,
                *[
                    (k, round(w @ ((p - y) ** 2), 6))
                    for k, p in bank.items()
                    if k in ("both", "authority", "stronger", "wide", "expand")
                ],
                flush=True,
            )
            compare(rows, s, policy, frame, z, bank)
    pd.DataFrame(rows).to_csv(OUT / "sumaccal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
