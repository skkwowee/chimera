"""Unakite. Does a gap in coverage materialize at the bomb location?

Primary fixed before scoring: strict development Brier on side-clocks
with at least two living players and an available C4 reference. Forecast
whether two seconds after a gun kill the nearest living player of that
side is >=225 game units farther from the reference than the closest at
the kill. Use actual 3D positions. A wipe or round end by then counts as
no event, never an exclusion. The reference stays fixed at the initial
holder, last recorded release, or observed planter location. This measures
spacing, not route travel time, intent or pressure at a moving C4.

Direct fits a response logit from the current roster, HP, local pressure,
timing and motion. Motion adds the surviving roster and its initial
distances and velocities, trained on realized sets in legal training
rounds only. At inference evaluate all 32 possibilities for that side
and integrate over held Iris Cross loss sets. No observed future event
or other held forecasts enter fitting. Compare uniform or rotated loss
assignments with count probabilities fixed. Still and Reverse apply
the same Motion fit after erasing or reversing the nearest surviving
players' earlier radial displacement, not their actual positions.
Static learns the conditional model without extra survivor motion.

The first call is made at the earliest eligible threshold crossing
in a round, larger probability across sides at tied timestamps.
Report actual gap prevalence on those alerts, frozen-vacancy survival,
and signed movement by surviving teammates. Topaz is the earlier
frozen model of site or task time. Its alerts originally targeted
a different endpoint. Some true Topaz events can resolve by movement
or play ending. Other actual gaps arise without a casualty. Paired
series intervals hold forecasts fixed and omit selection uncertainty.
Three otherwise ongoing side-clocks have missing future poses despite
no reported deaths. Label them as negatives and exclude for Verified
scoring only. Release uses the last release proxy when not held and
not planted. Unclaimed retrospectively retains only those still ongoing
with no intervening logged pickup. Carrier_team includes Ts carrying
the C4, who may be moving it away rather than losing access.

Exploratory controls. Danger uses Topaz's training-only individual
logistic death model with the same projected count probabilities.
Vector replaces the extra radial features with a one-second 3D
extrapolation from the prior half-second. Swapped substitutes another
living ally's displacement into those terms. The original controls
remain fixed. Median_move measures how the closest distance changes
from survivor starting positions to realized positions on correct
calls. Alert counts are at separate first crossings for each model.

Win rows fit an association between observed gaps and the winner above
direct state and realized casualty counts using only training rows.
Apply half the fitted logit change between Motion and the named alternative
to held Orchid Chain. Equal selects equal numbers alive at cutoff.
No held forecast enters a fit. Overlapping development panels only.
No independent confirmation.
"""

import numpy as np
import pandas as pd
from dahliagrid16 import grid
from orchidvalue16 import design, fit, intercept, observed, panel, predictors
from scipy.special import expit, logit
from topazvalue16 import BITS, CODE, FILE, ITEM, OUT, deaths, evaluate, first, hazard, read, rotate, scenarios


def prepare(z):
    tracks = grid(z)
    r = z["r"]
    with np.load(OUT / "fuseclock-local.npz") as f:
        k = pd.Index(f["r"]).get_indexer(r)
        post = (k >= 0) & (z["tick"] >= f["tick"][k])
        age = np.where(post, (z["tick"] - f["tick"][k]) / 64, 0)
        planter = f["bomb"][k[post]]
    z["plant"] = post
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        release = f["record"]
        wait = f["wait"]
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        c4, _, _, kit = f["fields"].transpose(2, 0, 1)
    now = tracks[:, 3]
    live = now[:, :, 5] > 0
    hand = c4 & live
    available = hand.any(1) | (release[:, 0] > 0) | post
    point = np.where(hand.any(1)[:, None], now[np.arange(len(r)), hand.argmax(1), :3], release[:, 5:8])
    point[post] = planter
    past, dead, _ = deaths(z)
    _, _, known, stalls = scenarios(z, past)
    np.testing.assert_array_equal(known, available)
    pool = (live.reshape(-1, 2, 5).sum(2) >= 2) & available[:, None] & z["active"][:, None]
    clock, side = np.where(pool)
    slot = 5 * side[:, None] + np.arange(5)
    a = clock[:, None]
    on = live[a, slot]
    remaining = z["remaining"][clock] > 128
    final = tracks[a, -1, slot]
    living = (final[:, :, 5] > 0) & remaining[:, None]
    expected = on & ~dead[a, slot] & remaining[:, None]
    unknown = (expected != living).any(1)
    print(
        "pose disagreement",
        unknown.sum(),
        (expected != living).sum(),
        z["kills"][clock[unknown]],
        remaining[unknown],
        final[unknown].sum((1, 2)),
    )
    assert not (living & ~expected).any()
    living[unknown] = False

    def distance(x):
        return np.linalg.norm(x[:, :, :3] - point[a], axis=2)

    d = distance(now[a, slot])
    old = distance(tracks[a, 0, slot])
    v = (d - old).clip(-125, 125)
    actual = np.where(living, distance(final), np.inf).min(1)
    near = np.where(on, d, np.inf).min(1)
    standby = np.where(living, d, np.inf).min(1)
    valid = living.any(1)
    retreat = valid & (actual - near >= 225)
    vacancy = valid & (standby - near >= 225)
    code = dead[a, slot] @ CODE
    frozen = stalls["fast"][clock, side, code]
    movement = np.where(valid, actual, 0) - np.where(valid, standby, 0)
    off = ~on[:, None, :] | BITS[None].astype(bool)
    travel = np.where(off, 1e5, d[:, None, :])
    order = travel.argsort(axis=2)
    firsts = np.take_along_axis(travel, order, axis=2)
    lead = firsts[:, :, 0]
    second = firsts[:, :, 1]
    lost = lead - near[:, None]
    safe = lead < 1e5
    more = second < 1e5
    barrier = (lost >= 225) & safe
    keep = ~(((~on)[:, None, :] & BITS.astype(bool)).any(2))
    prev = np.take_along_axis(v[:, None, :], order, axis=2)
    row = np.arange(len(d))
    best = order[:, 0, 0]
    subject = slot[row, best]
    hero = z["i"][clock]
    health = now[a, slot, 5]
    nearby = on & (d < near[:, None] + 225)
    delta = second[:, 0] - near
    base = np.c_[
        side,
        post[clock],
        z["seconds"][clock],
        age[clock],
        hand.any(1)[clock],
        live[clock].sum(1),
        on.sum(1),
        health.sum(1),
        near,
        delta,
        delta >= 225,
        nearby.sum(1),
        v[row, best],
        prev[:, 0, 1],
        np.linalg.norm(tracks[clock, 0, subject, :3] - now[clock, subject, :3], axis=1),
        subject == hero,
        hero // 5 == side,
        now[clock, subject, 5:9],
        z["pulse"][clock, 0, subject][:, [0, 2, 3, 5, 6, 9]],
        kit[clock, subject],
        past[clock, side],
    ]
    change = np.stack(
        [
            lost.clip(0, 800),
            barrier,
            np.clip(lost - 225, -225, 225),
            lost > 0,
            np.minimum(lead, 2000),
            more,
            (second - lead).clip(0, 500) * more,
            (~off).sum(2),
        ],
        axis=2,
    )

    def role(sign):
        motion = prev * sign
        return np.stack(
            [
                motion[:, :, 0],
                motion[:, :, 1] * more,
                motion[:, :, 0] * barrier,
                (lost + motion[:, :, 0] * 2 >= 225),
                motion[:, :, 0] * (lost > 0),
            ],
            axis=2,
        )

    actors = {k: role(s) for k, s in [("motion", 1), ("still", 0), ("reverse", -1)]}
    peer = rotate(live)[a, slot] % 5
    offset = now[a, slot, :3] - point[a]
    delta = now[a, slot, :3] - tracks[a, 0, slot, :3]
    delta *= np.minimum(1, 125 / np.linalg.norm(delta, axis=2).clip(1))[:, :, None]
    for mode, displacement in [("vector", delta), ("swapped", delta[row[:, None], peer])]:
        forward = np.linalg.norm(offset + 2 * displacement, axis=2)
        initial = np.linalg.norm(offset - displacement, axis=2)
        advance = np.take_along_axis((d - initial).clip(-125, 125)[:, None, :], order, axis=2)
        top = np.where(off, 1e5, forward[:, None, :]).min(2)
        speed = np.take_along_axis(np.linalg.norm(displacement, axis=2), order[:, :, 0], axis=1)
        actors[mode] = np.stack(
            [
                advance[:, :, 0],
                advance[:, :, 1] * more,
                speed,
                speed * (lead < 10),
                (top - lead).clip(-250, 250),
                (top - near[:, None] >= 225),
                np.minimum(top, 1500),
            ],
            axis=2,
        )
    wrong = BITS[:, peer].transpose(1, 0, 2) @ CODE
    return dict(
        clock=clock,
        side=side,
        base=base,
        code=code,
        stay=safe,
        valid=keep,
        actors=actors,
        change=change,
        topaz=stalls["fast"][clock, side],
        wrong=wrong,
        y=retreat,
        vacancy=vacancy,
        frozen=frozen,
        ongoing=valid,
        movement=movement,
        live=on,
        barrier=barrier,
        ended=~remaining,
        post=post[clock],
        nearest=subject,
        unknown=unknown,
        held=hand.any(1)[clock],
        dead=dead,
        unclaimed=(wait[clock] > 128) & remaining,
    )


def estimate(z, g, s):
    with np.load(OUT / f"irisnet-{s}-cross-local.npz") as f:
        ix = f["idx"]
        np.testing.assert_array_equal(z["kills"][ix], f["kills"])
        law = f["pred"][:, :1024].astype(float).reshape(-1, 32, 32)
    law /= law.sum((1, 2))[:, None, None]
    with np.load(OUT / "islegrid-local.npz") as f:
        tests = f[s + "_test"][:, np.searchsorted(f["r"], z["r"])]
    np.testing.assert_array_equal(ix, np.flatnonzero(z["active"] & tests.any(0)))
    c = g["clock"]
    sel = np.flatnonzero(tests[:, c].any(0))
    pos = np.searchsorted(ix, c[sel])
    prob = np.stack([law.sum(2), law.sum(1)], axis=1)[pos, g["side"][sel]]
    assert prob[~g["valid"][sel]].max() < 1e-7
    uniform = np.zeros_like(prob)
    for i in range(6):
        m = BITS.sum(1) == i
        valid = g["valid"][sel][:, m]
        uniform[:, m] = valid * (prob[:, m].sum(1) / valid.sum(1).clip(1))[:, None]
    np.testing.assert_allclose(uniform.sum(1), 1, atol=1e-6)
    y = g["y"].astype(float)
    code = g["code"]
    n = len(sel)
    output = {
        k: np.zeros(n)
        for k in ["direct", "motion", "static", "still", "reverse", "uniform", "rotate", "vector", "swapped"]
    }
    output["topaz"] = (g["topaz"][sel] * prob).sum(1)
    output["fixed"] = (g["barrier"][sel] * prob).sum(1)
    marked = np.zeros(n)
    scenarios = np.zeros((len(ix), 2, 32))
    change = g["change"]
    actors = g["actors"]
    for tr, te in zip(z["train"][s], tests, strict=True):
        use = tr[c]
        keep = te[c[sel]]
        v = sel[keep]
        if not len(v):
            continue
        marked[keep] += 1
        base = intercept(design(g["base"], use))
        beta = fit(base[use], y[use], 100)
        output["direct"][keep] = expit(base[v] @ beta)
        u = np.flatnonzero(use & g["stay"][np.arange(len(c)), code])
        for key in ["static", "motion", "vector"]:
            observed = change[u, code[u]]
            if key != "static":
                observed = np.c_[observed, actors[key][u, code[u]]]
            mu = observed.mean(0)
            sd = observed.std(0).clip(0.05)
            a = base[u]
            m = np.c_[a, ((observed - mu) / sd).clip(-5, 5)]
            coef = fit(m, y[u], 50)
            eta = (base[v] @ coef[: a.shape[1]])[:, None]
            price = coef[a.shape[1] :]
            for mode in {
                "static": ["static"],
                "motion": ["motion", "still", "reverse"],
                "vector": ["vector", "swapped"],
            }[key]:
                phi = change[v]
                if mode != "static":
                    phi = np.concatenate([phi, actors[mode][v]], axis=2)
                p = g["stay"][v] * expit(eta + ((phi - mu) / sd).clip(-5, 5) @ price)
                output[mode][keep] = (p * prob[keep]).sum(1)
                if mode == "motion":
                    scenarios[pos[keep], g["side"][v]] = p
                    output["uniform"][keep] = (p * uniform[keep]).sum(1)
                    output["rotate"][keep] = (np.take_along_axis(p, g["wrong"][v], axis=1) * prob[keep]).sum(1)
    np.testing.assert_array_equal(marked, 1)
    alive = (z["x"][ix, 1, :, 5] > 0).reshape(-1, 2, 5)
    danger = hazard(z, s, ix, g["dead"], np.stack([law.sum(2), law.sum(1)], axis=1), alive, scenarios)
    output["danger"] = danger[pos, g["side"][sel]]
    return sel, output


def prices(rows, z, g, s, ix, chain, x, sel, out):
    # Fit on training realizations only. Forecast movement probabilities
    # serve as held contrasts; zero contribution when a side is ineligible.
    total = len(z["r"])

    def matrix(v, inv):
        a = np.zeros((total, 2))
        a[g["clock"][inv], g["side"][inv]] = v
        return a

    all_rows = np.arange(len(g["clock"]))
    eligible = matrix(np.ones(len(all_rows)), all_rows)
    occupancy = matrix(g["y"], all_rows)
    forecast = {k: matrix(v, sel) for k, v in out.items()}
    counts = g["dead"].reshape(-1, 2, 5).sum(2)
    sign = z["sign"]
    y = np.where(sign > 0, z["frame"].win, 1 - z["frame"].win)

    def as_role(p):
        q = np.where(sign[:, None] > 0, p, p[:, ::-1])
        return np.c_[q, q * z["plant"][:, None]]

    ctx = np.c_[x, as_role(counts), as_role(eligible), as_role(matrix(g["base"][:, 8] / 500, all_rows))]
    values = as_role(occupancy)
    contrasts = {k: as_role(forecast["motion"] - forecast[k]) for k in ["direct", "static", "rotate", "danger"]}
    result = {"chain": chain}
    price = np.zeros((len(ix), 4))
    with np.load(OUT / "islegrid-local.npz") as f:
        tests = f[s + "_test"][:, np.searchsorted(f["r"], z["r"])]
    for tr, te in zip(z["train"][s], tests, strict=True):
        train = tr & z["active"]
        keep = te[ix]
        if not keep.any():
            continue
        # Construct no held feature rows from realized losses.
        a = intercept(design(ctx[train], np.ones(train.sum(), bool)))
        target = y[train]
        p = expit(a @ fit(a, target, 180))
        w = p * (1 - p)
        eye = np.eye(a.shape[1]) * 180
        eye[0, 0] = 0
        reg = a.T @ (w[:, None] * a) + eye
        v = values[train]
        f = v - a @ np.linalg.solve(reg, a.T @ (w[:, None] * v))
        coef = np.linalg.solve(f.T @ (w[:, None] * f) + np.eye(4) * 60, f.T @ (target - p))
        price[keep] = coef
    print("mean price", s, price.mean(0))
    for name, v in contrasts.items():
        tilt = sign[ix] * (v[ix] * price).sum(1)
        result[name + "_contrast"] = expit(logit(chain) + 0.5 * tilt)
    checks = [("chain", name) for name in result if name != "chain"]
    for name, mask in [
        ("all", np.ones(len(ix), bool)),
        ("post", z["plant"][ix]),
        ("equal", z["left"][ix] == z["right"][ix]),
    ]:
        frame = z["frame"].iloc[ix[mask]].reset_index(drop=True)
        evaluate(
            rows,
            s,
            "kill",
            name,
            frame,
            frame.win.to_numpy(float),
            {k: p[mask] for k, p in result.items()},
            checks,
            np.ones(mask.sum()),
            task="win",
        )


def run(rows, z, g, s, raw, x, obs, loss, shot):
    sel, out = estimate(z, g, s)
    ix, bank, _ = panel(z, obs, loss, shot, raw, x, s)
    prices(rows, z, g, s, ix, bank["chain"], x, sel, out)
    clock = g["clock"][sel]
    y = g["y"][sel]
    f = z["frame"].iloc[clock].reset_index(drop=True)
    tests = [(name, "motion") for name in out if name not in ("motion", "vector", "swapped")] + [
        ("motion", "vector"),
        ("swapped", "vector"),
    ]
    masks = {"all": np.ones(len(y), bool), "pre": ~g["post"][sel], "post": g["post"][sel]}
    masks.update(
        verified=~g["unknown"][sel],
        release=~g["held"][sel] & ~g["post"][sel],
        carrier_team=g["held"][sel] & (g["side"][sel] == 0),
    )
    masks["unclaimed"] = masks["release"] & g["unclaimed"][sel]
    for name, mask in list(masks.items()):
        evaluate(
            rows,
            s,
            "side",
            name,
            f[mask].reset_index(drop=True),
            y[mask].astype(float),
            {k: v[mask] for k, v in out.items()},
            tests,
            np.ones(mask.sum()),
            task="gap",
        )
    for key in ["topaz", "motion", "direct", "vector"]:
        for threshold in [0.2, 0.4, 0.65]:
            candidates = np.flatnonzero(out[key] >= threshold)
            c = clock[candidates]
            q = candidates[first(z["r"][c], z["tick"][c], out[key][candidates])]
            ii = sel[q]
            p = out[key][q]
            hit = y[q]
            if key == "vector" and s == "strict" and threshold == 0.65:
                for result in [True, False]:
                    a = np.flatnonzero(hit == result)
                    if len(a):
                        j = a[np.argmax(p[a])]
                        print(
                            "case",
                            z["kills"][clock[q[j]]],
                            f["map"].iat[q[j]],
                            f["round"].iat[q[j]],
                            g["side"][ii[j]],
                            p[j],
                            hit[j],
                            g["movement"][ii[j]],
                        )
            rows.append(
                dict(
                    split=s,
                    policy="call",
                    scope=str(threshold),
                    model=key,
                    task="gap",
                    n=len(q),
                    cases=hit.sum(),
                    false_alarm=(~hit).sum(),
                    obs=hit.mean(),
                    mean=p.mean(),
                    frozen=g["frozen"][ii].sum(),
                    vacancy=g["vacancy"][ii].sum(),
                    ended=g["ended"][ii].sum(),
                    kept=(g["vacancy"][ii] & hit).sum(),
                    covered=(g["vacancy"][ii] & ~hit).sum(),
                    new=(~g["vacancy"][ii] & hit).sum(),
                    topaz_hit=(g["frozen"][ii] & hit).sum(),
                    unknown=g["unknown"][ii].sum(),
                    median_move=np.median(g["movement"][ii][hit]),
                )
            )
            print(s, key, threshold, len(q), hit.sum(), p.mean(), flush=True)


def main():
    z = read()
    g = prepare(z)
    raw, x = predictors(z)
    obs, loss, shot = observed(z)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        run(rows, z, g, s, raw, x, obs, loss, shot)
    pd.DataFrame(rows).to_csv(OUT / "unakitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
