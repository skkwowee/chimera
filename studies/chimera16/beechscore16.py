"""Who will take the next kill after the opener?

Return means its victim is the opener, repeat means the shooter is
the opener. Require the next unique opposing gun kill through +320
ticks, within 128 ticks of that opener. The repeat count is a proxy,
not a claim that the victim tried to trade. Given uses observed opener
and time, race_given also reveals the opponent and the existence of
a fast contest. All other predictions average over possible openers.
Pair Brier includes no such event. All comparisons are development
only with fixed predictions and series resampling.
"""

import numpy as np
import pandas as pd
from beechnet16 import MAIN, SPLITS, TEST, immediate, opening, path
from birchnet16 import after
from history16 import OUT, development
from islegrid16 import I, J
from keelnet16 import DEATH, read
from larchnet16 import path as larch
from leanwarn16 import bounds
from northprior16 import forecast
from shoalgrid16 import REV
from shoalscore16 import checks
from tarnnet16 import path as tarn
from tarnscore16 import pair, score29
from wakenet16 import path as wake


def risk(p, y):
    p = p.clip(1e-6, 1 - 1e-6)
    return dict(brier=(p - y) ** 2, logloss=-np.log(np.where(y, p, 1 - p)), error=((p >= 0.5) != y).astype(float))


def alerts(rows, s, f, law, actual, time):
    group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for key, p in law.items():
        for cut in (0.05, 0.1, 0.2):
            x = p.sum(1)
            a = np.flatnonzero(x >= cut)
            if len(a) < 12:
                continue
            a = a[np.lexsort((f.seconds.to_numpy()[a], group[a]))]
            k = a[np.unique(group[a], return_index=True)[1]]
            hit = actual[key][k].sum(1) > 0
            right = actual[key][k, p[k].argmax(1)] > 0
            delay = time[k[hit]]
            lo, hi = bounds(hit, f.series.to_numpy()[k])
            rows.append(
                dict(
                    split=s,
                    policy="clock",
                    scope="alert",
                    task=key,
                    model="full",
                    n=len(k),
                    expected=x[k].mean(),
                    rate=hit.mean(),
                    hits=hit.sum(),
                    named=right.sum(),
                    cut=cut,
                    median=np.median(delay) / 64 if len(delay) else np.nan,
                    late=(delay > 64).sum(),
                    lo=lo,
                    hi=hi,
                )
            )


def report(rows, d, z, s):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    n = len(r)
    f = d.iloc[r].reset_index(drop=True)
    ok = r >= 0
    first, _, second = z["pos"][use].T
    a, b = first.clip(max=49), second.clip(max=49)
    start, _, end = z["delay"][use].T
    t = (start >= 64).astype(int)
    fast = (second < 50) & (end - start <= 128)
    repeat = fast & (I[a] == I[b])
    traded = fast & (I[a] == J[b])
    both = traded | repeat
    assert (end[fast] > start[fast]).all() and not (repeat & traded).any()
    assert (first[both] < 50).all()
    np.testing.assert_array_equal(traded, z["reply"][use] == 2)
    out = z["outcome"][use]
    code = np.where(first < 50, 1 + 7 * (2 * t + a // 25) + out, 0)
    goal = np.eye(29)[code]
    actual = np.eye(51)[second, :50]
    truth = {"return": actual * traded[:, None], "repeat": actual * repeat[:, None]}
    choice = np.where(repeat, b, REV[b])
    row = np.arange(n)
    p = opening(s, r)
    instant = immediate(z)[use]

    def load(file, key):
        with np.load(file) as h:
            np.testing.assert_array_equal(h["r"], r)
            return h[key].astype(float)

    aux = load(wake(s, "joint"), "fight")

    def combine(c):
        return 0.9 * forecast(p, c) + 0.1 * aux

    old = 0.25 * sum(
        load(file, "cond") for file in (larch(s, "linked"), tarn(s, "current"), after(s, "line"), after(s, "sync"))
    )
    prior = combine(old)
    np.testing.assert_allclose(prior, load(OUT / f"birchscore-{s}-local.npz", "half"), atol=1e-6)
    tests = list(MAIN) + (list(TEST) if s == "strict" else [])
    full = [(k, "full") for k in tests if k != "full"] + [("direct", "duel")]
    bank = {k: {} for k in ("return", "repeat", "second", "helper", "race", "given", "race_given", "role")}
    fight = {"birch": score29(prior, goal)}
    save = {"r": r, "birch": prior}
    forecasts = {}
    for k in tests:
        with np.load(path(s, k)) as h:
            np.testing.assert_array_equal(h["r"], r)
            cond = h["cond"].astype(float)
            answer = h["returns"].astype(float)
            again = h["repeat"].astype(float)
            q = h["timed"][:, :100].astype(float).reshape(n, 50, 2).sum(2)
            prob = h["given"][:, :100].reshape(n, 50, 2)[:, :, 0].astype(float)
            if k == "full":
                save["touch"] = (p * h["touch"]).sum((1, 2))
                save["touch_given"] = h["touch"][row, t, a]
                save["trade"] = answer
                save["repeat"] = again
                alerts(rows, s, f, {"return": answer, "repeat": again}, truth, end)
                save["given_return"] = cond[row, t, a, 4]
                save["given_repeat"] = h["threat"][row, t, a]
        assert (answer + again <= q + 1e-6).all()
        for name, pred in [("return", answer), ("repeat", again)]:
            bank[name][k] = pair(pred, truth[name])
        bank["second"][k] = pair(q, actual)
        race = np.stack([answer[:, REV], again], 2)
        true = np.stack([truth["return"][:, REV], truth["repeat"]], 2)
        bank["helper"][k] = pair(race.sum(2), true.sum(2))
        diff = race - true
        bank["race"][k] = dict(
            ordered=(diff**2).sum((1, 2)) + diff.sum((1, 2)) ** 2,
            outcome=(diff.sum(1) ** 2).sum(1) + diff.sum((1, 2)) ** 2,
        )
        give = cond[row, t, a]
        bank["given"][k] = dict(
            branch=((give - np.eye(7)[out]) ** 2).sum(1),
            trade=(give[:, 4] - traded) ** 2,
            fall=(give @ DEATH - DEATH[out]) ** 2,
        )
        rw = prob[row, choice]
        tr = prob[row, REV[choice]]
        bank["race_given"][k] = risk(tr / (rw + tr).clip(min=1e-12), traded)
        bank["role"][k] = risk(race[row, choice, 0] / race[row, choice].sum(1).clip(min=1e-12), traded)
        law = combine(cond)
        fight[k] = score29(law, goal)
        forecasts[k] = law
        save[k] = law
    for k, values in bank.items():
        scope = {"given": first < 50, "race_given": both, "role": both}.get(k, ok)
        checks(rows, s, f, k, values, full, scope, "clock")
    checks(rows, s, f, "combined", fight, full + [("birch", k) for k in ["direct", "full", "duel"]], ok, "clock")
    pool = 0.5 * (prior + forecasts["full"])
    save["pool"] = pool
    fight["pool"] = score29(pool, goal)
    for key, mask in [("all", ok), ("small", z["valid"][use].sum(1) <= 20), ("opening", f.seconds.to_numpy() == 10)]:
        checks(rows, s, f, key, fight, [("birch", "pool"), ("birch", "full"), ("direct", "full")], mask)
    if s == "strict":
        for part, mask in dict(
            contest=both,
            trade=traded,
            repeat=repeat,
            lethal=instant,
            other=(first < 50) & ~instant,
            slow=(start >= 64) & both,
            quick=(start < 64) & both,
        ).items():
            good = f.win.to_numpy() == (I[a] < 5)
            lo, hi = bounds(good[mask], f.series.to_numpy()[mask])
            rows.append(
                dict(
                    split=s,
                    policy="clock",
                    scope="observed",
                    task=part,
                    model="full",
                    n=mask.sum(),
                    hits=good[mask].sum(),
                    rate=good[mask].mean(),
                    lo=lo,
                    hi=hi,
                    trades=traded[mask].mean(),
                    repeats=repeat[mask].mean(),
                    survive=1 - DEATH[out[mask]].mean(),
                )
            )
    np.savez(OUT / f"beechscore-{s}-local.npz", **save)
    print(s, flush=True)


if __name__ == "__main__":
    z = read()
    d = development()[0]
    rows = []
    for s in SPLITS:
        report(rows, d, z, s)
    pd.DataFrame(rows).to_csv(OUT / "beechscore.csv", index=False, float_format="%.10f")
