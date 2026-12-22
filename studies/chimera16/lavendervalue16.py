"""Lavender. Forecast a four-second postplant checkpoint from a gun kill.

Fixed primary: add half of the estimated incremental value of an on-time
CT at the checkpoint over conditioning on losses alone to Jasmine Finish.
Evaluate on all 1,537 postplant active gun kill clocks under strict folds.
All models use the same legal training landmarks from Kalmia, including
periodic observations. Only training rows supply realized checkpoint
features. No held model predictions enter fitting. Compare first eligible
kill, earlier vs later, and no ongoing defuse. Repeated observations of a
round share a split. Series intervals do not cover refitting or selection.

Each side keeps all, loses some, or loses all currently alive players.
Predict CT then T loss classes, allowing simultaneous or unrelated
losses. Integrate the chance a surviving defender still has time to reach
the planting position and finish, conditional on each scenario. Approximate
with straight distance at 225 units per second and kit at the original
pause, plus progress on any continuous defuse by the checkpoint. A CT
defuse already completed counts as on time. Truncate at round end.
This proxy ignores walls, kit pickup, exact bomb placement and whether
the player wants to save. Future evidence only defines training targets
and scoring labels. Report separate aggregate on-time and loss accuracy.

Compare identical features forecasting win directly and via loss-only
and full checkpoints. Increment is primary. Net shifts Finish by half
of the full checkpoint price difference between Clash and Clock. Zone
replaces the on-time requirement with an on-time CT within 225 units
or a completed defuse. Clash is Kalmia's T/CT firing readiness, aim,
smoke and ray aggregates plus movement toward or away from the bomb.
Pressure keeps approach and T coverage of the bomb but omits the
extra engagement and movement features. Clock omits motion and pressure. Static drops motion
and direct player-on-player clash features. Kit rotates the current kit
among living CTs in features only. Roles are refitted. Blends use an
equal mix with Finish. Corrections clip the adjusted probability. These
are estimates available to a spectator and imply no cause or perception.

Exploratory diagnostics after observing the loss discrimination gain.
Direct_shift and Count_shift mimic Net with direct and loss-only prices.
Moves retains Pressure and the extra CT movement counts without engagement.
Loss labels include any cause at ticks 1..256, truncated at the round end.
Timing rows partition the all-clock paired Brier difference by first CT death
age, with none including any early end. Alerts nominate the first clock per
round above 60% for any CT death during the next four seconds. Conditioning
on the actual death lag is retrospective scoring only.
"""

import numpy as np
import pandas as pd
from kalmiavalue16 import OUT, SPLITS, design, evaluate, features, first, fit, intercept, load, rounds
from scipy.special import expit


def labels(z, span=256):
    n = len(z["r"])
    count = z["live"].reshape(n, 2, 5).sum(2)
    left = np.full((n, 2), -1)
    ready = np.zeros(n, bool)
    zone = np.zeros(n, bool)
    lag = np.zeros(n, int)
    for key, begin, mark, x, events in rounds(z["d"]):
        sel = np.flatnonzero(z["r"] == key)
        if not len(sel):
            continue
        for t in np.flatnonzero((x == 0).all((1, 2))):
            if t > 0:
                x[t] = x[t - 1]
        for j in sel:
            t = min(len(x) - 1, int(z["tick"][j] - begin) + span)
            a = int(z["tick"][j] - begin)
            hit = np.flatnonzero(((x[a + 1 : t + 1, 5:, 0] <= 0) & z["live"][j, 5:]).any(1))
            if len(hit):
                lag[j] = hit[0] + 1
            live = x[t, :, 0] > 0
            left[j] = live.reshape(2, 5).sum(1)
            assert not (live & ~z["live"][j]).any()
            complete = events[: t + 1, :, 2].any()
            eligibility = live[5:]
            if complete:
                assert eligibility.any()
                zone[j] = ready[j] = True
                continue
            if not eligibility.any():
                continue
            dst = np.linalg.norm(x[t, 5:, 2:5] - mark, axis=1)
            eta = np.maximum(0, dst - 55) / 225
            for c in np.flatnonzero(eligibility & (x[t, 5:, 1] > 0)):
                stop = np.flatnonzero(x[: t + 1, c + 5, 1] <= 0)
                eta[c] = -(t - (stop[-1] + 1 if len(stop) else 0)) / 64
            slack = 40 - t / 64 - eta - np.where(z["x"][j, 5:, 15] > 0, 5.0, 10.0)
            ok = eligibility & (slack >= 0)
            ready[j] = ok.any()
            zone[j] = (ok & (dst <= 225)).any()
    assert (left >= 0).all() and (left <= count).all()
    status = (left < count).astype(int) + (left == 0)
    np.testing.assert_array_equal(lag > 0, status[:, 1] > 0)
    return count, status, ready, zone, lag


def prep(c, t, qty, clock, ok=None):
    # Loss status 0=no attrition, 1=partial, 2=wipe.
    a = np.c_[
        c > 0,
        c == 2,
        t > 0,
        t == 2,
        (c > 0) & (t > 0),
        (c > 0) * qty[:, 1],
        (t > 0) * qty[:, 0],
        (t == 2) * clock,
        (c == 2) * clock,
    ]
    if ok is None:
        return a
    return np.c_[a, ok, ok * clock, ok * (t == 2), ok * (c > 0), ok * qty[:, 0], ok * qty[:, 1]]


def project(x, z, target, u, v, progress=False):
    qty, status, ready, zone, _ = target
    success = zone if progress else ready
    ct = status[:, 1]
    ts = status[:, 0]
    clock = z["age"] / 40
    y = 1 - z["ct"]
    m = intercept(design(x, u))

    def estimate(tx, y, mask, penalty=80):
        if len(np.unique(y[mask])) < 2:
            b = np.zeros(tx.shape[1])
            b[0] = np.log((y[mask].sum() + 1) / ((~y[mask].astype(bool)).sum() + 1))
            return b
        return fit(tx[mask], y[mask].astype(float), penalty)

    def model(a, target, loss, train):
        # Separate occurrence and extinction given any loss among multiple survivors.
        return estimate(a, target > 0, train), estimate(a, target == 2, train & (target > 0) & (loss > 1))

    def classes(a, beta, n):
        p = expit(a @ beta[0])
        q = np.where(n == 1, 1.0, expit(a @ beta[1]))
        return np.c_[1 - p, p * (1 - q), p * q]

    prob_c = classes(m[v], model(m, ct, qty[:, 1], u), qty[v, 1])

    def cond(c, qty=qty, clock=clock):
        return np.c_[c > 0, c == 2, (c > 0) * qty[:, 1], (c == 2) * clock]

    def make(raw):
        center = raw[u].mean(0)
        sd = raw[u].std(0).clip(0.05)
        return lambda a: ((a - center) / sd).clip(-5, 5)

    enc = make(cond(ct))
    beta_t = model(np.c_[m, enc(cond(ct))], ts, qty[:, 0], u)

    def checkpoint(c, t, ok=None):
        return prep(c, t, qty, clock, ok)

    state = checkpoint(ct, ts)
    stateplus = checkpoint(ct, ts, success)
    f = make(state)
    g = make(stateplus)
    base = np.c_[m, f(state)]
    full = np.c_[m, g(stateplus)]
    beta_on = estimate(base, success, u & (ct != 2))
    count_price = estimate(base, y, u)
    price = estimate(full, y, u)
    direct = expit(m[v] @ estimate(m, y, u))
    on = loss = p = q = total = 0.0
    for c in range(3):
        cv = np.full(v.sum(), c)
        prob_t = classes(np.c_[m[v], enc(cond(cv, qty[v], clock[v]))], beta_t, qty[v, 0])
        for t in range(3):
            tv = np.full(v.sum(), t)
            w = prob_c[:, c] * prob_t[:, t]
            total += w
            state_v = np.c_[m[v], f(prep(cv, tv, qty[v], clock[v]))]
            feasible = expit(state_v @ beta_on) * (c != 2)
            on += w * feasible
            loss += w * (c != 0)
            p += w * expit(state_v @ count_price)
            for k, mass in [(0, 1 - feasible), (1, feasible)]:
                scenario = g(prep(cv, tv, qty[v], clock[v], np.full(v.sum(), k)))
                q += w * mass * expit(np.c_[m[v], scenario] @ price)
    np.testing.assert_allclose(total, 1)
    return np.c_[p, q, direct, on, loss]


def panel(z, raw, target, s):
    r = z["r"]
    kills = z["kills"]
    n = len(kills)
    with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
        j = np.searchsorted(f["idx"], z["ix"])
        ix = np.flatnonzero((j < len(f["idx"])) & (f["idx"][j.clip(max=len(f["idx"]) - 1)] == z["ix"]))
        np.testing.assert_array_equal(kills[ix], f["kills"][j[ix]])
        finish = f["finish"][j[ix]]
    with np.load(OUT / "islegrid-local.npz") as f:
        i = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][i], r)
        tr = f[s + "_train"][:, i]
        te = f[s + "_test"][:, i]
    np.testing.assert_array_equal(ix, np.flatnonzero(te[:, :n].any(0)))
    seen = np.zeros(len(ix))
    forecasts = {}
    for u, test in zip(tr, te, strict=True):
        keep = test[ix]
        if not keep.any():
            continue
        assert not (u & test).any()
        assert not np.intersect1d(r[u], r[test]).size
        v = test & (np.arange(len(r)) < n)
        seen[keep] += 1
        for key in ["clash", "clock", "zone", "pressure", "static", "kit", "moves"]:
            source = "clash" if key == "zone" else key
            if key == "moves":
                m = intercept(design(raw[source], u))
                pred = np.zeros((v.sum(), 5))
                pred[:, 4] = expit(m[v] @ fit(m[u], (target[1][u, 1] > 0).astype(float), 80))
            else:
                pred = project(raw[source], z, target, u, v, key == "zone")
            forecasts.setdefault(key, np.zeros((len(ix), 5)))[keep] = pred
    np.testing.assert_array_equal(seen, 1)
    assert all(np.isfinite(a).all() for a in forecasts.values())
    base, full, direct, _, _ = forecasts["clash"].T

    def adjust(delta):
        return (finish + delta * 0.5).clip(0.001, 0.999)

    win = dict(
        finish=finish,
        increment=adjust(full - base),
        counts=(base + finish) / 2,
        deadline=(full + finish) / 2,
        direct=(direct + finish) / 2,
        solo=full,
        net=adjust(full - forecasts["clock"][:, 1]),
    )
    for key, p in forecasts.items():
        if key != "moves":
            win[key] = adjust(p[:, 1] - p[:, 0])
    win["direct_shift"] = adjust(direct - forecasts["clock"][:, 2])
    win["count_shift"] = adjust(base - forecasts["clock"][:, 0])
    return ix, win, forecasts


def main():
    z = load()
    target = labels(z)
    _, status, possible, zone, lag = target
    n = len(z["ix"])
    print(
        "kill clocks, deadline, near, CT loss, CT wipe",
        n,
        possible[:n].sum(),
        zone[:n].sum(),
        (status[:n, 1] > 0).sum(),
        (status[:n, 1] == 2).sum(),
        flush=True,
    )
    raw = features(z)
    assert raw["clash"].shape[1] == raw["pressure"].shape[1] + 20
    raw["moves"] = np.c_[raw["pressure"], raw["clash"][:, -5:]]
    rows = []
    for s in SPLITS:
        ix, win, forecasts = panel(z, raw, target, s)
        scope = dict(post=np.arange(len(ix)), first=first(z["r"][ix], z["tick"][ix], -ix))
        if s == "strict":
            scope.update(
                inactive=np.flatnonzero(~z["actual"][ix]),
                early=np.flatnonzero(z["age"][ix] < 25),
                late=np.flatnonzero(z["age"][ix] >= 25),
            )
        tasks = {
            "win": (1 - z["ct"], win),
            "available": (possible, {k: a[:, 3] for k, a in forecasts.items() if k not in ("zone", "moves")}),
            "loss": (status[:, 1] > 0, {k: a[:, 4] for k, a in forecasts.items() if k != "zone"}),
        }
        for key, (target_y, scores) in tasks.items():
            for name, g in scope.items():
                tests = (
                    [
                        ("finish", "increment"),
                        ("finish", "deadline"),
                        ("finish", "net"),
                        ("finish", "direct_shift"),
                        ("finish", "count_shift"),
                        ("direct_shift", "net"),
                        ("counts", "deadline"),
                        ("direct", "deadline"),
                    ]
                    if key == "win"
                    else [("clock", "clash"), ("pressure", "clash")]
                )
                if name == "post":
                    if key == "win":
                        tests.extend(
                            [
                                ("finish", "solo"),
                                ("finish", "direct"),
                                ("finish", "zone"),
                                ("clock", "increment"),
                                ("static", "increment"),
                                ("kit", "increment"),
                                ("pressure", "increment"),
                            ]
                        )
                    else:
                        tests.extend([("static", "pressure"), ("kit", "pressure")])
                if key == "loss" and name == "post":
                    tests.append(("moves", "clash"))
                start = len(rows)
                evaluate(
                    rows,
                    s,
                    "kill",
                    name,
                    z["frame"].iloc[ix[g]].reset_index(drop=True),
                    target_y[ix[g]].astype(float),
                    {k: a[g] for k, a in scores.items()},
                    tests,
                    np.ones(len(g)),
                    task=key,
                )
                result = rows[start]
                if name in ["post", "first"]:
                    print(
                        s,
                        key,
                        name,
                        len(g),
                        *(round(result[k], 7) for k in ["base", "score", "gain", "low", "high"]),
                        flush=True,
                    )
        clash = forecasts["clash"][:, 4]
        control = forecasts["moves"][:, 4]
        ages = lag[ix]
        gain = (control - (ages > 0)) ** 2 - (clash - (ages > 0)) ** 2
        for label, mask in [
            ("none", ages == 0),
            ("immediate", (ages > 0) & (ages < 32)),
            ("short", (ages >= 32) & (ages < 64)),
            ("long", ages >= 64),
        ]:
            rows.append(
                dict(
                    split=s,
                    policy="kill",
                    task="timing",
                    scope=label,
                    ref="moves",
                    model="clash",
                    n=mask.sum(),
                    contribution=gain[mask].sum() / len(ix),
                )
            )
        for key in ["clock", "moves", "clash"]:
            p = forecasts[key][:, 4]
            g = np.flatnonzero(p >= 0.60)
            if not len(g):
                continue
            g = g[first(z["r"][ix[g]], z["tick"][ix[g]], -ix[g])]
            at = ages[g]
            rows.append(
                dict(
                    split=s,
                    policy="kill",
                    task="alert",
                    scope="first60",
                    model=key,
                    n=len(g),
                    rounds=len(scope["first"]),
                    mean=p[g].mean(),
                    obs=(at > 0).mean(),
                    hits=(at > 0).sum(),
                    false=(at == 0).sum(),
                    half_second=(at >= 32).sum(),
                    one_second=(at >= 64).sum(),
                )
            )
            if s == "strict" and key == "clash":
                for b in g[np.argsort(-(p - control)[g])[:5]]:
                    j = ix[b]
                    print(
                        "alert",
                        z["kills"][j],
                        z["frame"]["map"].iat[j],
                        z["frame"]["round"].iat[j],
                        z["age"][j],
                        ages[b],
                        1 - z["ct"][j],
                        round(control[b], 4),
                        round(p[b], 4),
                    )
        if s == "strict":
            for b in np.argsort(-abs(win["increment"] - win["finish"]))[:6]:
                j = ix[b]
                print(
                    "example",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    z["age"][j],
                    status[j],
                    possible[j],
                    1 - z["ct"][j],
                    *(round(win[k][b], 4) for k in ["finish", "increment", "deadline", "net"]),
                )
    pd.DataFrame(rows).to_csv(OUT / "lavendervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
