"""Beryl. Project the danger of an unanswered death at Almandine +64.

Development only. Primary on the strict unchanged-roster clocks. Add
half the priced change in predicted unanswered deaths to Revised,
moving from current lines to a simultaneous projection of all living
players. Negative control reverses movement for all. The player
label is an opposing firearm death within the next 128 ticks without
a living teammate killing the attacker by gun within the following
64 ticks. The response must be strictly later, the responder cannot
die by the response tick and the round must still be live or ending.
An early end without an answer counts as unanswered. Other deaths
and no deaths count as negatives. No selection by future events.

Current uses pose, gear, remaining numbers, relative motion, recent
fire, damage, step flags and smoke-aware lines multiplied by aim
and coarse readiness. Four quarter-second steps use wall-clipped
constant velocity and frozen aim, stance and smoke. Single adds the
best incoming threat and whether the target already faces back.
Cover models coincident threat from other enemies and teammates'
access to the same shooter. Against the fitted Cover weights,
Wrong reassigns only projected return coverage among live enemies
and Reverse substitutes reversed motion. The cover estimates do
not imply perception or a deliberate attempt to support.

Fit per-player risks and logit prices using only each training fold.
Prices condition on numbers, team resources, bomb phase and time.
Updates to Revised use expected T and CT loss counts, omitting higher
moments and correlations. Also update the earlier +32 prior to see
whether the new tactical forecast might duplicate this information.
Individual scores weight living players equally within each clock.
Round forecasts weight each eligible decision equally. First means
earliest eligible unchanged-roster decision per round. Refits overlap.
Series intervals condition on predictions, ignoring model search.

Exploratory after the primary. Distinguish new lines against a
currently screened player, continuing exposure, and simultaneous
exposure to multiple opponents with aim-readiness score at least
exp(-1) each, roughly 15 degrees. Peer permutes the projected
summaries among living teammates, preserving current information.
Line includes projected incoming visibility only. Assess the first
30 percent call per round, naming the highest-risk live player
at the first qualifying pause. Report the unconditional share with
at least half a second or a full second of warning. These are
subsets of hits, not additional eligibility rules. Fixed-score
series intervals on precision and paired same-clock comparisons.
Alerts are offline spectator estimates only.
"""

import numpy as np
import pandas as pd
from almandinebank16 import load
from gapfresh16 import rotate
from scipy.special import expit, logit
from ulmusbank16 import REV, K
from zeolitevalue16 import OUT, SPLITS, evaluate, first


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    lag = np.zeros_like(z["live"], int)
    death = np.zeros_like(z["live"], bool)
    trade = death.copy()
    for k in np.flatnonzero(z["active"]):
        _, tick, a, b, weapon, kind, _ = ev[lo[k] : hi[k]].T
        age = tick - z["tick"][k]
        killed = (age > 0) & (age <= 192) & (b >= 0) & (kind == 1)
        if not killed.any():
            continue
        assert (age[killed] <= z["remaining"][k]).all()
        gone = np.full(10, 193)
        np.minimum.at(gone, b[killed], age[killed])
        gun = killed & (weapon > 0) & (a >= 0) & (a // 5 != b // 5)
        for u in np.flatnonzero(gun & (age <= 128)):
            j = b[u]
            assert z["live"][k, j]
            death[k, j] = True
            lag[k, j] = age[u]
            v = np.flatnonzero(gun & (b == a[u]) & (a != j) & (age > age[u]) & (age <= age[u] + 64))
            trade[k, j] = np.any(gone[a[v]] > age[v])
    print("death trade unanswered", death.sum(), trade.sum(), (death & ~trade).sum(), flush=True)
    return death & ~trade, lag


def support(edge, other):
    # Rows are possible victims, columns are opposing shooters.
    incoming = edge[..., 1][:, REV].reshape(len(edge), 10, 5, -1)
    back = edge[:, :, :, 1].reshape(incoming.shape)
    clear = edge[..., 0][:, REV].reshape(incoming.shape)
    ally = back.reshape(len(edge), 2, 5, 5, -1)
    returns = (ally.sum(2, keepdims=True) - ally).reshape(back.shape).clip(0, 1)
    rival = (incoming.sum(2, keepdims=True) - incoming).clip(0, 1)
    shifted = np.take_along_axis(returns, other[:, :, :, None], axis=2)
    scale = np.exp(-np.arange(incoming.shape[-1], dtype="f") * 0.28)

    def best(x):
        return (x * scale).max((2, 3))

    def cover(ret):
        return np.stack(
            [best(rival * incoming), best(ret * incoming), best(ret * clear), best(incoming * (1 - back) * (1 - ret))],
            2,
        )

    alone = np.stack([best(clear), best(incoming), best(back), best(incoming * (1 - back))], 2)
    return alone, cover(returns), cover(shifted), ((incoming >= np.exp(-1)).sum(2) >= 2).any(2)


def features(z):
    r, j = np.where(z["active"][:, None] & z["live"])
    with np.load(OUT / "berylbank-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        edge = f["edges"]
    assert edge.shape == (len(z["i"]), 50, 9, 3)
    x = z["x"][:, 1]
    live = z["live"]
    peers = rotate(live)
    other = peers[:, K].reshape(len(x), 10, 5) % 5
    cur, static, _, _ = support(edge[:, :, :1], other)
    np.testing.assert_array_equal(cur[r, j, 0], edge[:, :, 0, 0][:, REV].reshape(len(edge), 10, 5).max(2)[r, j])
    single, joint, wrong, multi = support(edge[:, :, 1:5], other)
    rev, backward, _, _ = support(edge[:, :, 5:], other)
    slot = np.arange(10)
    ally = (slot // 5 == j[:, None] // 5) & (slot != j[:, None]) & live[r]
    foe = (slot // 5 != j[:, None] // 5) & live[r]
    pos = x[:, :, :3]
    p = pos[r, j]
    delta = pos[r] - p[:, None]
    gap = np.linalg.norm(delta, axis=2)
    pace = pos - z["x"][:, 0, :, :3]
    closing = ((pace[r, j, None] - pace[r]) * delta).sum(2) / gap.clip(10)
    close = np.exp(-gap / 650)
    local = x[r, j]
    context = np.c_[
        j // 5,
        j == z["i"][r],
        ally.sum(1),
        foe.sum(1),
        z["plant"][r],
        local[:, 5:8],
        local[:, 8] <= 0,
        local[:, 9] > 0,
        local[:, 14] > 0,
        np.linalg.norm(pace[r, j], axis=1),
        (close * ally).max(1),
        (close * foe).max(1),
        (closing * close * foe).max(1),
        z["history"][r, j].sum(1),
    ].astype("f")
    current = np.c_[context, cur[r, j], static[r, j]]
    piece = np.c_[current, single[r, j]]
    models = dict(
        stock=context,
        current=current,
        line=np.c_[current, single[r, j, 0]],
        single=piece,
        cover=np.c_[piece, joint[r, j]],
    )
    controls = dict(
        peer=np.c_[current, single[r, peers[r, j]], joint[r, peers[r, j]]],
        reverse=np.c_[current, rev[r, j], backward[r, j]],
        wrong=np.c_[piece, wrong[r, j]],
    )
    live_count = live.reshape(len(live), 2, 5).sum(2)
    resources = (x[:, :, 5:8] * live[:, :, None]).reshape(len(live), 2, 5, 3).sum(2)
    state = np.c_[
        live_count,
        live_count**2,
        resources.reshape(len(x), -1),
        z["plant"],
        z["seconds"].clip(0, 115),
        z["plant"] * z["seconds"],
    ]
    groups = dict(
        screen=cur[r, j, 0] == 0,
        opening=(cur[r, j, 0] == 0) & (single[r, j, 0] > 0),
        current=cur[r, j, 0] > 0,
        multi=multi[r, j],
    )
    return r, j, models, controls, state, groups


def fit(x, y):
    # Low-dimensional regularized logistic fit. Use local training scaling.
    mu = x.mean(0, dtype=float)
    scale = x.std(0, dtype=float).clip(0.03)

    def apply(a):
        t = ((a - mu) / scale).clip(-6, 6).astype("f")
        return np.c_[np.ones(len(t), "f"), t]

    a = apply(x)
    beta = np.zeros(a.shape[1], "f")
    beta[0] = logit(y.mean().clip(0.001, 0.999))
    penalty = np.eye(len(beta), dtype="f") * 120
    penalty[0, 0] = 0
    for _ in range(24):
        p = expit(a @ beta)
        info = a.T @ (a * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(info, a.T @ (y - p) - penalty @ beta)
        beta += step / max(1, abs(step).max() / 0.5)
        if abs(step).max() < 0.00005:
            break
    assert abs(step).max() < 0.002, (step, beta, len(x))
    return lambda q: expit(apply(q) @ beta), beta / np.r_[1, scale]


def solve(z, s, d, y):
    r, j, models, controls, state, groups = d
    i = np.flatnonzero(z["active"] & z["test"][s].any(0))
    with np.load(OUT / f"almandinevalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], i)
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        bank = {k: f[k] for k in ["previous", "revised", "latest", "damage", "from_kill", "base"]}
    row, col = np.where(z["live"][i])
    sel = np.flatnonzero(z["test"][s].any(0)[r])
    np.testing.assert_array_equal(r[sel], i[row])
    np.testing.assert_array_equal(j[sel], col)
    probs = {k: np.full(len(sel), np.nan) for k in [*models, *controls]}
    costs = np.zeros((len(i), 2))
    marked = np.zeros(len(i))
    loss = y.reshape(len(y), 2, 5).sum(2)
    target = y[r, j].astype("f")
    win = z["frame"].win.to_numpy("f")
    for train, test in zip(z["train"][s], z["test"][s], strict=True):
        u = test[i]
        if not u.any():
            continue
        tr = train & z["active"]
        assert not np.intersect1d(z["r"][tr], z["r"][i[u]]).size
        active = tr[r]
        v = u[row]
        for name, x in models.items():
            predict, _ = fit(x[active], target[active])
            probs[name][v] = predict(x[sel[v]])
            if name == "cover":
                for key, m in controls.items():
                    probs[key][v] = predict(m[sel[v]])
        _, beta = fit(np.c_[state[tr], loss[tr]], win[tr])
        costs[u] = beta[-2:]
        marked[u] += 1
    np.testing.assert_array_equal(marked, 1)
    assert np.isfinite(list(probs.values())).all()

    def price(a):
        return np.bincount(row, a * costs[row, col // 5], minlength=len(i))

    for name in ["cover", "single", "wrong", "reverse"]:
        shift = price(probs[name] - probs["current"])
        bank[name] = expit(logit(bank["revised"]) + 0.5 * shift)
    shift = price(probs["cover"] - probs["stock"])
    for k in ["revised", "previous", "damage", "latest"]:
        bank[k + "_stock"] = expit(logit(bank[k]) + 0.5 * shift)
    shift = price(probs["cover"] - probs["current"])
    bank["full"] = expit(logit(bank["revised"]) + shift)
    bank["early"] = expit(logit(bank["previous"]) + 0.5 * shift)
    print(s, "cost", costs.mean(0), "rows", len(i), len(sel), "events", int(target[sel].sum()), flush=True)
    return i, row, col, probs, bank, {k: v[sel] for k, v in groups.items()}


def score(rows, z, s, i, r, j, probs, bank, groups, y, lag):
    frame = z["frame"].iloc[i].reset_index(drop=True)
    live = z["live"][i].sum(1)
    win = frame.win.to_numpy(float)
    labels = y[i[r], j].astype(float)
    tests = [(k, "cover") for k in ["stock", "current", "single", "reverse", "wrong", "peer", "line"]] + [
        ("current", "single")
    ]
    a = len(rows)
    evaluate(
        rows,
        s,
        "+64",
        "all",
        frame.iloc[r].reset_index(drop=True),
        labels,
        probs,
        tests,
        1 / live[r],
        task="unanswered",
    )
    for v in rows[a:]:
        print(s, v["ref"], v["model"], *[round(v[k], 7) for k in ["base", "score", "gain", "low", "high"]], flush=True)
    if s == "strict":
        for key, mask in groups.items():
            if mask.sum() < 50:
                continue
            subset = {k: q[mask] for k, q in probs.items()}
            evaluate(
                rows,
                s,
                "+64",
                key,
                frame.iloc[r[mask]].reset_index(drop=True),
                labels[mask],
                subset,
                [("current", "cover"), ("single", "cover"), ("line", "cover"), ("wrong", "cover")],
                1 / live[r[mask]],
                task="unanswered",
            )
            print("group", key, mask.sum(), labels[mask].sum(), flush=True)
    alerts(rows, z, s, i, r, j, frame, probs, labels, lag[i[r], j], groups)
    scope = dict(all=np.arange(len(i)), first=first(z["r"][i], z["tick"][i], -i))
    if s == "strict":
        count = z["live"][i].reshape(len(i), 2, 5).sum(2)
        scope.update(tied=np.flatnonzero(count[:, 0] == count[:, 1]), multi=np.flatnonzero(count.min(1) >= 2))
    for name, g in scope.items():
        tests = [
            ("revised", "cover"),
            ("single", "cover"),
            ("reverse", "cover"),
            ("wrong", "cover"),
            ("previous", "early"),
        ]
        if name == "all":
            tests += [
                ("revised", "full"),
                ("revised", "single"),
                ("revised", "reverse"),
                ("base", "cover"),
                ("from_kill", "cover"),
            ]
            tests += [(k, k + "_stock") for k in ["previous", "revised", "damage", "latest"]]
        a = len(rows)
        evaluate(
            rows,
            s,
            "+64",
            name,
            frame.iloc[g].reset_index(drop=True),
            win[g],
            {k: v[g] for k, v in bank.items()},
            tests,
            np.ones(len(g)),
        )
        q = rows[a]
        print(s, name, "win", *[round(q[k], 7) for k in ["base", "score", "gain", "low", "high"]], flush=True)
    if s == "strict":
        for h in np.argsort(-(probs["cover"] - probs["current"]))[:4]:
            p = r[h]
            print(
                "case",
                z["kills"][i[p]],
                frame["map"].iat[p],
                frame["round"].iat[p],
                j[h],
                *[round(probs[k][h], 4) for k in ["current", "single", "cover"]],
                labels[h],
                bank["revised"][p],
                bank["cover"][p],
                win[p],
                flush=True,
            )


def alerts(rows, z, s, i, r, j, frame, probs, y, lag, groups):
    rd = z["r"][i[r]]
    stamp = z["tick"][i[r]]
    for key in ("cover", "current"):
        p = probs[key]
        order = np.lexsort((j, -p, stamp, rd))
        ok = order[p[order] >= 0.3]
        call = ok[np.unique(rd[ok], return_index=True)[1]]
        assert len(call) > 0
        hits = call[y[call] > 0]
        left = np.sum(lag[hits] >= 32)
        long = np.sum(lag[hits] >= 64)
        rate = y[call].mean()
        f = frame.iloc[r[call]].reset_index(drop=True)
        # Resample mean precision over whole series.
        from tidetail16 import intervals

        ci = intervals(f, np.ones(len(call)) / len(call), y[call, None].astype(float))
        rows.append(
            dict(
                split=s,
                policy="+64",
                scope="first30",
                task="alert",
                ref="threshold",
                model=key,
                n=len(call),
                rounds=len(np.unique(rd)),
                series=f.series.nunique(),
                obs=rate,
                mean=p[call].mean(),
                hits=len(hits),
                false=len(call) - len(hits),
                rate_low=ci["series_low"][0],
                rate_high=ci["series_high"][0],
                lead32=left,
                lead64=long,
                mean_seconds=lag[hits].mean() / 64,
                screen=groups["screen"][call].sum(),
            )
        )
        print("alerts", s, key, len(call), len(hits), left, long, round(rate, 4), round(p[call].mean(), 4), flush=True)
        if s == "strict" and key == "cover":
            for k in hits[(lag[hits] >= 64) & groups["opening"][hits]][:2]:
                print(
                    "advance",
                    z["kills"][i[r[k]]],
                    frame["map"].iat[r[k]],
                    frame["round"].iat[r[k]],
                    j[k],
                    lag[k],
                    probs["current"][k],
                    p[k],
                    flush=True,
                )


def main():
    z, _ = load()
    np.testing.assert_array_equal(z["tick"], z["kills"][:, 1] + 64)
    d = features(z)
    y, lag = labels(z)
    rows = []
    for s in SPLITS:
        score(rows, z, s, *solve(z, s, d, y), y, lag)
    pd.DataFrame(rows).to_csv(OUT / "berylvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
