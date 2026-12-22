"""Cerussite. Which pair will decide the first gun kill after two more quiet seconds?

Lazulite development pauses only. Require a quiet previous second, two
live players per side and one opposing pair within 1200 units preplant.
Any discharge or opposing HP at ticks +1..127, no enemy gun kill by
+320, or a tie on the first gun kill is none. Score every original pause.
Future roles, survival and action times never filter forecasts.

Fixed primary. Strict held summed Brier for the unordered pair among
25 possibilities plus none. Compare Passage to Height with a common
Height timing model. This isolates who meets, without needing to guess
which player gets the kill or whether a fight will start at all.
A separate conditional logistic head estimates T vs CT getting the
kill using the same prior lanes and readiness under every assignment.
Marginalize over all opponents to name shooter or victim. Conditional
diagnostics on realized outcomes are secondary, as are all variants.

Clock models use Apatite's controls, including roster, movement, aim,
readiness, immediate and projected lines. Factor no action through
tick 127 and a qualifying kill given that wait, using only training rows
in the appropriate risk sets. Append blocks via one joint Newton update
on the training folds, as in Lazulite. All pair models fully refit.
Straight and Corridor timing are the exact Lazulite variants. Height
adds vertical separation and stacked-floor proxies on top of Straight.
Pair Height uses 3D and horizontal proximity, height, past separation,
current lines, smoke and both players' readiness, aim and projected
openings over the next second at prior velocity.

Equal splits killer side evenly. Broad uses all unique first opposing
gun kills by +320 on the same training pauses to learn killer side, even
if a player fired within the first two seconds. Lanes directly predicts
the killer without assigning an opponent as in Lazulite.

Passage adds a barrier proxy for short range opponents separated by
a long path on the nav mesh and both current and recent accessibility.
Use the shorter directed path to allow either player to reach the
other, with Pairpaths fallbacks. Include one-second closure clipped
before projecting. Flat substitutes undirected paths. Wrong moves
the detour to different living T and CT, preserving the distribution
of excess path length, but leaves direct range, height and motion
unchanged. Still uses only current detour, Stale the previous detour,
Reverse reverses the inferred route closure. These are geometry
approximations, no claim about intent, perception or causality.

Exploratory matched analysis picks two currently wall-blocked pairs
sharing one player, with similar Height scores (within a factor two),
within 1300 units and vertical differences within 100 of each other.
Close requires direct distances within 150 but excess routes differing
by at least 300. Loose uses 300 and 250. Maximize the weaker predicted
pair probability per pause before observing the result. Here Correct
and Other count kills on the smaller and larger detour pair. Rate and
Prob are observed and expected differences per pause, Low and High
bound their residual. Distance and Detour are the average differences.
Shared role need not involve the same kill direction.

Strict excludes overlap in team, event or map, Teams allows shared maps,
Maps holds out only the map. Overlapping refits. Positive gain means
lower Brier. Intervals use 10,000 whole-series resamples of paired fixed
predictions. Calls take the earliest qualifying pause per round per
threshold. Action and time are median seconds to first action and
first gun kill on correct calls. Examples chosen retrospectively.
No independent evaluation.
"""

import numpy as np
import pandas as pd
from edgepick16 import fit, sides
from history16 import OUT
from irokocue16 import logistic
from lazulitecue16 import design, first, labels, plans, routes, sample
from peonycue16 import slot
from scheelitecue16 import shift
from scipy.special import expit, softmax
from sugilitecue16 import forecast
from tidetail16 import intervals

T = np.arange(25) // 5
C = 5 + np.arange(25) % 5


def data(z, f, extra):
    p = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[z["absolute"]]
    link = p[:, :, T, C]
    other = p[:, :, C, T]
    state, b = sides(f["state"])
    valid = z["live"][:, T] & z["live"][:, C]
    np.testing.assert_array_equal(valid, state[..., 0] > 0)
    now = link[:, 1, :, 0]
    ago = link[:, 0, :, 0]
    h = z["snap"][..., 2]
    diff = np.abs(h[:, T] - h[:, C])
    vertical = np.exp(-diff / 100)
    xy = np.sqrt(np.maximum(0, now**2 - diff**2))
    radial = np.exp(-now / 500)
    horizontal = np.exp(-xy / 500)
    aim = state[..., 2] + b[..., 2]
    mutual = state[..., 2] * b[..., 2]
    wall = state[..., 13]
    open_ = f["x"][..., 2]
    ready = state[..., 16] + b[..., 16]
    speed = state[..., 22] + b[..., 22]

    def pack(*v):
        return np.stack(v, axis=-1).astype("f") * valid[:, :, None]

    def pool(v):
        return np.c_[v.max(1), v.sum(1)]

    height = pack(
        vertical * radial,
        (diff > 120) * radial,
        (diff > 240) * horizontal,
        horizontal,
        vertical * radial * aim,
        vertical * radial * (1 - wall),
    )
    facing = pack(
        radial,
        radial**2,
        np.exp(-ago / 500),
        np.minimum(now / 1600, 2),
        (ago - now).clip(-400, 400) / 400,
        aim,
        mutual,
        aim * radial,
        state[..., 7] + b[..., 7],
        wall,
        state[..., 15],
        wall * radial,
        wall * aim,
        state[..., 9] + b[..., 9],
        state[..., 11] + b[..., 11],
        ready,
        ready * aim,
        state[..., 18] + b[..., 18],
        state[..., 20] + b[..., 20],
        speed,
        speed * radial,
        open_,
        open_ * aim,
        open_ * radial,
        f["x"][..., 4],
    )
    current = np.concatenate([facing, height], 2)
    straight = extra["straight"][1]
    basic = np.c_[straight, pool(height)]
    times = dict(straight=straight, corridor=extra["corridor"][1], height=basic)
    ranks = dict(height=current)
    detour = np.minimum(link[..., 3], other[..., 3]) - link[..., 0]
    assert detour.min() >= -0.01
    rotated = shift(z["live"][:, :5])[:, T] * 5 + shift(z["live"][:, 5:])[:, C - 5]
    z.update(
        screen=(state[..., 13] == 0) & (state[..., 14] == 0), detour=detour[:, 1], direct=now, dz=diff, available=valid
    )
    for key in ["passage", "still", "wrong", "stale", "reverse", "flat"]:
        d = detour
        if key == "wrong":
            d = np.take_along_axis(d, rotated[:, None], axis=2)
        elif key == "flat":
            d = link[..., 1] - link[..., 0]
        elif key == "stale":
            d = np.repeat(d[:, :1], 2, axis=1)
        length = now + d[:, 1]
        previous = ago + d[:, 0]
        access = np.exp(-length / 650)
        blocked = radial * (1 - np.exp(-d[:, 1] / 450))
        barrier = pack(
            access, blocked, access * aim, access * (1 - wall) * (1 - open_), blocked * (1 - wall), access * speed
        )
        if key not in ("still", "stale"):
            rate = np.clip(previous - length, -350, 350)
            if key == "reverse":
                rate = -rate
            projected = np.exp(-np.maximum(length - 1.5 * rate, 0) / 550)
            motion = pack(projected, projected * aim, access * rate / 350, projected * (1 - open_))
            barrier = np.concatenate([barrier, motion], axis=2)
        times[key] = np.c_[basic, pool(barrier)]
        ranks[key] = np.concatenate([current, barrier], axis=2)
    return times, ranks


def timing(x, y, models, cv):
    train, test = tuple(np.stack(u) for u in zip(*cv, strict=True))
    _, q = forecast(x, models, dict(wait=y["wait"]), (train, test))
    _, p = forecast(x, models, dict(kill=y["kill"]), (train & y["wait"], test))
    freq = {key: value * p["kill"][key] for key, value in q["wait"].items()}
    return freq, q["wait"], p["kill"]


def roles(z, y, ranks, lanes, cv):
    n = len(z["r"])
    valid = z["available"]
    hit = y["kill"]
    k = z["killer"]
    v = z["victim"]
    pair = np.where(k < 5, k * 5 + v - 5, v * 5 + k - 5)
    actual = (np.arange(25) == pair[:, None]) & hit[:, None]
    assert (actual.sum(1) == hit).all() and valid[actual].all()
    pred = {key: np.zeros((n, 25)) for key in ranks}
    side = np.zeros((n, 25))
    broad = np.zeros_like(side)
    actor = np.zeros((n, 10))
    all_kill = (z["when"] <= 320) & ((z["kill"] == z["when"][:, None, None]).sum((1, 2)) == 1)
    for train, test in cv:
        use = train & hit
        for tag, x in ranks.items():
            beta = fit(x[use], valid[use], actual[use])
            pred[tag][test] = softmax(np.where(valid[test], x[test] @ beta, -np.inf), 1)
        # Direction learned from observed training pairs only. A slot's
        # contribution is reused under all candidate opponent choices.
        for mask, output in [(use, side), (train & all_kill, broad)]:
            player = lanes[mask]
            a = pair[mask]
            row = np.arange(len(a))
            difference = player[row, T[a]] - player[row, C[a]]
            sd = difference.std(0).clip(min=0.07)
            beta = logistic(np.c_[np.ones(len(row)), difference / sd], k[mask] < 5, penalty=180.0)
            power = lanes[test] @ (beta[1:] / sd)
            output[test] = expit(beta[0] + power[:, T] - power[:, C])
        beta = fit(lanes[use], z["live"][use], k[use, None] == np.arange(10))
        actor[test] = softmax(np.where(z["live"][test], lanes[test] @ beta, -np.inf), axis=1)
    for p in pred.values():
        np.testing.assert_allclose(p.sum(1), 1)
    return actual, pred, side, broad, actor


def role_map(p, t):
    # First 25 T shooting CT, next 25 CT shooting T, T-major within each.
    a = p * t
    b = p * (1 - t)

    def at(x, axis):
        return x.reshape(-1, 5, 5).sum(axis)

    return dict(pair=p, duel=np.c_[a, b], shooter=np.c_[at(a, 2), at(b, 1)], victim=np.c_[at(b, 2), at(a, 1)])


def evaluate(z, y, s, timing, actual, ranks, side, broad, actor):
    rows = []
    n = len(y["kill"])
    all_ = np.ones(n, bool)
    q, quiet, fatal = timing
    truth = role_map(actual.astype(float), (z["killer"] < 5)[:, None])
    law = {key: role_map(p, side) for key, p in ranks.items()}
    law.update(equal=role_map(ranks["passage"], np.full_like(side, 0.5)), broad=role_map(ranks["passage"], broad))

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

    tests = [(m, "passage") for m in ranks if m != "passage"]
    clocks = [("straight", "height"), ("corridor", "height"), ("raw", "passage"), ("corridor", "passage"), *tests]
    compare("clock", "kill", y["kill"], q, clocks)
    compare("clock", "quiet", y["wait"], quiet, clocks)
    compare("clock", "conditional", y["kill"], fatal, clocks, y["wait"])
    for target, t in truth.items():
        bank = {key: l[target] for key, l in law.items()}
        fixed = {key: q["height"][:, None] * p for key, p in bank.items()}
        full = {key: q.get(key, q["passage"])[:, None] * p for key, p in bank.items()}
        full["timing"] = q["passage"][:, None] * bank["height"]
        extra = []
        if target != "pair":
            extra = [("equal", "passage"), ("equal", "broad"), ("passage", "broad")]
        if target == "shooter":
            bank["lanes"] = actor
            fixed["lanes"] = actor * q["height"][:, None]
            full["lanes"] = actor * q["passage"][:, None]
            extra += [("lanes", "passage"), ("lanes", "broad")]
        compare("fixed", target, t, fixed, tests + extra)
        compare("conditional", target, t, bank, tests + extra, y["kill"])
        compare("joint", target, t, full, [*tests, *extra, ("height", "timing"), ("timing", "passage")])
        if target == "pair" and s == "strict":
            r = np.arange(n)
            closest = np.where(z["available"], z["direct"], np.inf).argmin(1)
            same = z["dz"][r, closest] < 64
            for group, mask in [
                ("non_nuke", z["frame"]["map"].to_numpy() != "nuke"),
                ("same_z", same),
                ("detour", z["detour"][r, closest] > 500),
                ("low_detour", z["detour"][r, closest] <= 500),
            ]:
                compare(group, target, t, fixed, [("height", "passage")], mask)
                compare(group, "kill", y["kill"], q, [("height", "passage")], mask)
    actual_seen = actual.argmax(1)
    observed = {key: u[np.arange(n), actual_seen] for key, u in [("passage", side), ("broad", broad)]}
    observed["equal"] = np.full(n, 0.5)
    compare(
        "given_pair",
        "tside",
        z["killer"] < 5,
        observed,
        [("equal", "passage"), ("equal", "broad"), ("passage", "broad")],
        y["kill"],
    )
    return rows, law, truth


def contrasts(z, y, rate, law, truth):
    # Select one prospective challenge per clock by the reference
    # probabilities and observed geometry only. Pair one shared player
    # with two different plausible opponents. Both must be blocked.
    rows = []
    q = rate[0]
    h = law["height"]["pair"]
    p = law["passage"]["pair"]
    short = np.arange(len(h))
    d = z["direct"]
    e = z["detour"]
    vertical = z["dz"]
    eligible = z["available"] & z["screen"] & (d <= 1300)
    for label, cut, band in [("close", 300, 150), ("loose", 250, 300)]:
        best = np.zeros(len(h))
        quick = np.zeros(len(h), int)
        slow = quick.copy()
        for a, b in zip(*np.where(np.triu((T[:, None] == T) | (C[:, None] == C), k=1)), strict=True):
            use = eligible[:, a] & eligible[:, b] & (np.abs(d[:, a] - d[:, b]) <= band)
            use &= (np.abs(vertical[:, a] - vertical[:, b]) <= 100) & (np.abs(e[:, a] - e[:, b]) >= cut)
            weaker = np.minimum(h[:, a], h[:, b])
            use &= (weaker * 2 >= np.maximum(h[:, a], h[:, b])) & (weaker > best)
            best[use] = weaker[use]
            first = e[use, a] < e[use, b]
            quick[use] = np.where(first, a, b)
            slow[use] = np.where(first, b, a)
        mask = best > 0
        # All pauses enter the descriptive rate, including negatives.
        for group, m in [(label, mask), (label + "_non_nuke", mask & (z["frame"]["map"].to_numpy() != "nuke"))]:
            i = short[m]
            n = len(i)
            assert n > 10
            j = quick[m]
            k = slow[m]
            # Excess rate for the lower-detour pair over the other.
            t = truth["pair"][i, j] - truth["pair"][i, k]
            old = q["height"][m] * (h[i, j] - h[i, k])
            new = q["passage"][m] * (p[i, j] - p[i, k])
            ci = intervals(z["frame"].iloc[i], np.ones(n) / n, np.column_stack([t, t - old, t - new]))
            for a, (model, margin) in enumerate([("equal", np.zeros(n)), ("height", old), ("passage", new)]):
                rows.append(
                    dict(
                        split="strict",
                        scope="matched",
                        target=group,
                        model=model,
                        n=n,
                        events=int((t != 0).sum()),
                        correct=(t > 0).sum(),
                        other=(t < 0).sum(),
                        rate=t.mean(),
                        prob=margin.mean(),
                        residual=(t - margin).mean(),
                        low=ci["series_low"][a],
                        high=ci["series_high"][a],
                        series=ci["series_n"][a],
                        distance=np.mean(d[i, j] - d[i, k]),
                        detour=np.mean(e[i, j] - e[i, k]),
                    )
                )
    return rows


def example(z, k, tag, p, forecast, baseline):
    fr = z["frame"].iloc[k]

    def desc(index):
        return (
            slot(T[index]),
            slot(C[index]),
            int(z["direct"][k, index]),
            int(z["dz"][k, index]),
            int(z["direct"][k, index] + z["detour"][k, index]),
        )

    e = forecast[k].argmax()
    alt = baseline[k].argmax()
    print(
        tag,
        fr["demo"],
        "round",
        fr["round"],
        "seconds",
        fr["seconds"],
        "row",
        z["absolute"][k],
        "tick",
        z["tick"][k],
        "chosen",
        desc(e),
        "p",
        round(float(p[k]), 4),
        "height",
        desc(alt),
        round(float(baseline[k, alt]), 4),
        "lead",
        z["lead"][k],
        "kill",
        slot(z["killer"][k]),
        slot(z["victim"][k]),
        z["when"][k],
        "trade",
        slot(z["who"][k]),
        z["trade"][k],
        "net",
        z["plus"][k],
        z["minus"][k],
        "T won",
        fr["win"],
    )


def alerts(z, y, timing, law, truth):
    rows = []
    n = len(z["r"])
    q = timing[0]
    for model in ("height", "passage", "broad"):
        when = q["passage" if model == "broad" else model]
        for target, thresholds in [
            ("clock", [0.20, 0.30]),
            ("pair", [0.05, 0.08, 0.10, 0.15, 0.20]),
            ("shooter", [0.08, 0.12, 0.15]),
            ("victim", [0.08, 0.12, 0.15]),
            ("duel", [0.05, 0.08, 0.1]),
        ]:
            if model == "broad" and target in ("pair", "clock"):
                continue
            if target == "clock":
                pred = when[:, None]
                outcome = y["kill"][:, None]
            else:
                pred = when[:, None] * law[model][target]
                outcome = truth[target]
            prob = pred.max(1)
            guess = pred.argmax(1)
            correct = outcome[np.arange(n), guess] > 0
            for cut in thresholds:
                ix = first(z, prob, cut)
                if not len(ix):
                    continue
                hit = np.zeros(n, bool)
                hit[ix] = correct[ix]
                rows.append(
                    dict(
                        split="strict",
                        scope="calls",
                        target=target,
                        model=model,
                        threshold=cut,
                        n=len(ix),
                        events=hit.sum(),
                        rate=correct[ix].mean(),
                        prob=prob[ix].mean(),
                        miss=len(ix) - hit.sum(),
                        early=int((~y["wait"][ix]).sum()),
                        other=int((y["kill"][ix] & ~correct[ix]).sum()),
                        action=np.median(z["lead"][hit]) / 64 if hit.any() else np.nan,
                        time=np.median(z["when"][hit]) / 64 if hit.any() else np.nan,
                        held=(hit & y["held"]).sum(),
                        trade=(hit & y["trade"]).sum(),
                        won=(hit & y["won"]).sum(),
                    )
                )
                if model == "passage" and target == "pair" and cut == 0.08:
                    old = q["height"][:, None] * law["height"][target]
                    changed = old.argmax(1) != guess
                    for tag, flag in [
                        ("switch", hit & changed),
                        ("retained", hit & y["held"]),
                        ("trade", hit & y["trade"]),
                        ("miss", ~hit & y["kill"]),
                        ("early", ~hit & ~y["wait"]),
                    ]:
                        subset = ix[flag[ix]]
                        if len(subset):
                            k = subset[np.argmax(prob[subset])]
                            example(z, k, tag, prob, pred, old)
    return rows


def main():
    z, f = sample()
    y = labels(z)
    forms, x, _ = design(z, f)
    extra = routes(z, f)
    times, ranks = data(z, f, extra)
    rows = []
    for s, cv in plans(z).items():
        rate = timing(x, y, times, cv)
        choice = roles(z, y, ranks, forms["lanes"], cv)
        values, law, truth = evaluate(z, y, s, rate, *choice)
        rows += values
        if s == "strict":
            rows += alerts(z, y, rate, law, truth)
            rows += contrasts(z, y, rate, law, truth)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cerussitecue.csv", index=False, float_format="%.10g")
    sel = (
        (df.target == "pair")
        & (df.scope.isin(["fixed", "conditional", "joint"]))
        & ((df.base == "height") | (df.split == "strict"))
    )
    print(
        df.loc[
            sel, ["split", "scope", "base", "model", "brier", "reference", "gain", "low", "high", "previous", "correct"]
        ]
        .round(7)
        .to_string(index=False)
    )
    call = (df.scope == "calls") & (df.model == "passage")
    print(
        df.loc[call, ["target", "threshold", "n", "events", "rate", "prob", "action", "time", "early", "other"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
