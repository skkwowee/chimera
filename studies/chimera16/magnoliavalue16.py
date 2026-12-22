"""Magnolia. Time the next opposing gun death involving a fresh killer.

Primary fixed before scoring on the 10,255 active development gun kills.
Add half of the difference between a conditional and matched direct win
forecast to Jasmine Finish. The conditional forecast marginalizes the
first subsequent gun kill involving the shooter: immediate (1..63 ticks)
or delayed (64..128), each trade or repeat, else none. A trade means the
shooter dies to an opponent before shooting another opponent dead. Other
deaths may intervene. A repeat is the converse. Both teams must have
survivors including the killer at the observation tick. No requirement
on future survival or time remaining. Events after round end never count.
These labels describe replay events, not deliberate retaliation or intent.

Separate logistic heads for early engagement, early direction, late
engagement given no early one and late direction. Only training labels
select the conditional fits. Held predictions integrate both windows.
Clock, HP and stock define Material. Challenge adds player-specific
geometry, approximate sight, readiness, opposing aim, nearby cover, gun
damage, firing, steps, and movement in the last quarter second. Pulse
features use the last 32 ticks through the kill. Earlier uses poses from
16 ticks before with the same surviving players and current pulse.
Peer retains actual stock and aggregate damage with the killer and
transfers the killer role in engagement features to another live ally,
where one exists. All refit under the same splits. Replay estimates cannot
establish hearing or vision. Matched direct and conditional price fits
both use current Access and Challenge predictors for the same events.

Compare omitting late prices, pooling timing and changing only engagement
probability inputs, with direct blends as controls. All corrections clipped.
Strict, teams, maps, and extra overlap. First uses first eligible kill
per round by tick then input order. Intervals resample series at fixed
predictions. The delayed alert threshold is applied to all clocks before
scoring including early resolutions and short follow-up as misses.

After observing the primary and high-score overprediction, test Route
including Camellia's possible lines under projected motion, Rotated
moving those route features among living enemies and Tree using a
boosted hazard with the same inputs. All use unchanged prices, so their
comparisons test only distribution forecasts. Price outputs in
Matched and Path are standalone forecasts, Blend and Integrated average
those with Finish. Other win variants add half of a conditional minus
matched forecast difference to Finish.

Exploratory diagnostics isolate direction from timing. Hold Challenge
engagement probability in each window fixed. Substitute the conditional
trade versus repeat proportions from Material for both windows (Timing),
only the first (No_early_role), or only the second (No_late_role).
Direction reverses this comparison by adding Challenge proportions to
Material event probabilities. Current inventory and true killer role
remain in the pricing functions throughout. For response and pricing
use the first unique qualifying event, with no qualifying ties observed.
An observed kill at the pause establishes eligibility, not an outcome.
"""

import numpy as np
import pandas as pd
from dahliavalue16 import OUT, design, design_inputs, development, evaluate, first, fit, ground, intercept, read, rotate
from scipy.special import expit


def encounters(z, slot, at):
    row = np.arange(len(slot))
    slots = np.arange(10)
    me = row, slot
    live = z["x"][:, 1, :, 5] > 0
    foes = z["ok"]
    mates = live & ~foes & (slots != slot[:, None])
    effective = foes & live
    x = z["x"][:, at]
    pulse = z["pulse"][:, 0]
    g = z["geom"][:, at]
    incoming = g[row, :, slot]
    outgoing = g[me]
    gun = (z["weapon"][:, at] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    comp = g[..., 6] * gun[:, :, None]
    cover = (comp * mates[:, :, None]).max(1)
    other = (comp * mates[:, None, :]).max(2)
    delta = x[:, :, :3] - x[me][:, None, :3]
    dist = np.linalg.norm(delta, axis=2).clip(min=1)
    move = x[:, :, :3] - z["x"][:, 0, :, :3] if at == 1 else np.zeros_like(delta)
    closing = -(move * delta).sum(2) / dist
    advance = (move[me][:, None] * delta).sum(2) / dist
    rel = np.minimum(1, np.exp(-dist / 700))
    attack = incoming[:, :, 6] * (0.2 + 0.8 * gun)
    repeat = outgoing[:, :, 6] * (0.2 + 0.8 * gun[me][:, None])

    def peak(a):
        return (a * effective).max(1)

    def total(a):
        return (a * effective).sum(1)

    visible = incoming[:, :, 3]
    aimed = rel * incoming[:, :, 4]
    return np.c_[
        peak(rel),
        total(rel),
        total(visible),
        total(outgoing[:, :, 3]),
        total(incoming[:, :, 2]),
        peak(attack),
        peak(repeat),
        peak(attack * (1 - repeat)),
        peak(repeat * (1 - attack)),
        total(attack),
        total(repeat),
        peak(attack * cover),
        peak(attack * other),
        peak(attack * (1 - cover)),
        peak(aimed * (1 - visible)),
        peak(outgoing[:, :, 4] * rel),
        total(rel * pulse[:, :, 0]),
        total(rel * pulse[:, :, 3]),
        total(pulse[:, :, 7]),
        total(pulse[:, :, 8]),
        x[me][:, 5] / 100,
        gun[me],
        x[me][:, 8].clip(0, 30),
        np.linalg.norm(move[me], axis=1).clip(max=65),
        pulse[me][:, 2],
        pulse[me][:, 9],
        peak(rel * closing.clip(-64, 64)),
        peak(rel * advance.clip(-64, 64)),
        total(attack * closing.clip(-64, 64)),
        total(aimed * closing.clip(-64, 64)),
        peak(attack * x[:, :, 5] / 100),
    ]


def corridor(z):
    # Nav-weighted static line opportunities, including both moving and stationary positions.
    row = np.arange(len(z["r"]))
    ok = z["ok"]
    peer = np.broadcast_to(np.arange(10), ok.shape).copy()
    for n in range(2, 6):
        rows, slots = np.where((ok.sum(1)[:, None] == n) & ok)
        peer[rows, slots] = np.roll(slots.reshape(-1, n), 1, axis=1).ravel()
    nav = z["nav"]
    i = z["i"]
    x = z["x"][:, 1]
    incoming = z["geom"][row, 1, :, i]
    outgoing = z["geom"][row, 1, i]
    mates = (x[:, :, 5] > 0) & ~ok & (np.arange(10) != i[:, None])
    cover = (z["geom"][:, 1, :, :, 6] * mates[:, :, None]).max(1)
    earlier = z["geom"][row, 0, :, i]
    counter = z["geom"][row, 0, i]
    pulse = z["pulse"][:, 0]
    gun = (z["weapon"][:, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    foe = x[:, :, 5] / 100

    def blocks(a):
        ray = a[:, :, 0]
        unseen = ray * (1 - incoming[:, :, 3]) * (1 - outgoing[:, :, 3])
        back = a[:, :, 4] * gun
        forward = a[:, :, 3]
        pressure = back * (1 - cover)
        exposed = ray * (1 - incoming[:, :, 3]) * incoming[:, :, 4]
        data = (
            np.stack(
                [
                    ray,
                    a[:, :, 1],
                    a[:, :, 2],
                    forward,
                    back,
                    unseen,
                    pressure,
                    back * foe,
                    back * (1 - incoming[:, :, 3]),
                    forward * (1 - outgoing[:, :, 3]),
                    exposed,
                    back * pulse[:, :, 0],
                    back * pulse[:, :, 3],
                    ray * incoming[:, :, 0],
                    ray * (1 - foe),
                    ray * earlier[:, :, 3],
                    ray * counter[:, :, 3],
                    ray * incoming[:, :, 3],
                    ray * outgoing[:, :, 3],
                    a[:, :, 5],
                    np.sqrt(ray.clip(0, 1)),
                    ray * (1 - ray),
                ],
                axis=2,
            )
            * ok[:, :, None]
        )
        return np.c_[data.max(1), data[:, :, :7].sum(1)]

    return blocks(nav), blocks(nav[row[:, None], peer])


def tree_hazard(m, y, u, v):
    from sklearn.ensemble import HistGradientBoostingClassifier

    def pred(out, mask):
        w = u & mask
        tree = HistGradientBoostingClassifier(
            max_iter=40,
            max_leaf_nodes=7,
            learning_rate=0.10,
            min_samples_leaf=40,
            l2_regularization=7,
            random_state=42,
            early_stopping=False,
        )
        tree.fit(m[w], out[w])
        return tree.predict_proba(m[v])[:, 1]

    early = (y == 1) | (y == 2)
    late = y >= 3
    p = pred(early, u)
    q = pred(y == 1, early)
    d = (1 - p) * pred(late, ~early)
    a = pred(y == 3, late)
    return np.c_[1 - p - d, p * q, p * (1 - q), d * a, d * (1 - a)]


def predictors(z):
    ground(z)
    z["open"] = z["remaining"] > 0
    d, h = development()[:2]
    raw = design_inputs(z, d, h)
    shooter = z["i"]
    sub = rotate(z["x"][:, 1, :, 5] > 0)[np.arange(len(shooter)), shooter]
    z["sub"] = sub != shooter
    current = encounters(z, shooter, 1)
    estimates = dict(
        material=raw["stock"],
        challenge=np.c_[raw["stock"], current],
        earlier=np.c_[raw["stock"], encounters(z, shooter, 0)],
        peer=np.c_[raw["stock"], encounters(z, sub, 1)],
    )
    route, swapped = corridor(z)
    estimates["route"] = np.c_[estimates["challenge"], route]
    estimates["rotated"] = np.c_[estimates["challenge"], swapped]
    estimates["tree"] = estimates["route"]
    return estimates, np.c_[raw["access"], current]


def classes(z):
    when = z["when"]
    trade = z["trade"]
    assert ((when < 129) == (z["helper"] >= 0)).all()
    return np.where(when > 128, 0, 1 + (~trade).astype(int) + 2 * (when >= 64))


def hazard(m, y, u, v):
    def pred(out, mask):
        w = u & mask
        beta = fit(m[w], out[w].astype(float), 125)
        return expit(m[v] @ beta)

    early = (y == 1) | (y == 2)
    late = y >= 3
    p = pred(early, u)
    q = pred(y == 1, early)
    d = (1 - p) * pred(late, ~early)
    a = pred(y == 3, late)
    w = np.c_[1 - p - d, p * q, p * (1 - q), d * a, d * (1 - a)]
    np.testing.assert_allclose(w.sum(1), 1)
    return w


def exposure(z, t):
    trade = (t == 1) | (t == 3)
    repeat = (t == 2) | (t == 4)
    return np.c_[
        trade,
        repeat,
        trade * (z["left"] == 1),
        repeat * (z["right"] == 1),
        trade * z["plant"],
        repeat * z["plant"],
        t == 3,
        t == 4,
        (t == 3) * z["plant"],
        (t == 4) * z["plant"],
    ].astype(float)


def panel(z, s, raw, control, y):
    r = z["r"]
    won = np.where(z["sign"] > 0, z["frame"].win.to_numpy(float), 1 - z["frame"].win.to_numpy(float))
    with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
        ix = f["idx"]
        finish = f["finish"]
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
    with np.load(OUT / "islegrid-local.npz") as f:
        j = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][j])
        tr, te = f[s + "_train"][:, j], f[s + "_test"][:, j]
    np.testing.assert_array_equal(ix, np.flatnonzero(z["active"] & te.any(0)))
    np.testing.assert_array_equal(tr, z["train"][s])
    masks = exposure(z, y)
    grid = np.stack([exposure(z, np.full(len(r), k)) for k in range(5)], 1)
    probs = {key: np.zeros((len(ix), 5)) for key in raw}
    price = np.zeros_like(probs["challenge"])
    pooled = np.zeros_like(price)
    direct = np.zeros(len(ix))
    hits = np.zeros(len(ix))
    for train, test in zip(tr, te, strict=True):
        keep = test[ix]
        if not keep.any():
            continue
        assert not np.intersect1d(r[train], r[test]).size
        u = train & z["active"]
        v = ix[keep]
        hits[keep] += 1
        for name, a in raw.items():
            probs[name][keep] = tree_hazard(a, y, u, v) if name == "tree" else hazard(intercept(design(a, u)), y, u, v)
        m = intercept(design(control, u))
        direct[keep] = expit(m[v] @ fit(m[u], won[u], 180))
        center = masks[u].mean(0)
        scale = masks[u].std(0).clip(0.05)
        for q, n in [(price, 10), (pooled, 6)]:
            extra = ((masks[u] - center) / scale)[:, :n]
            beta = fit(np.c_[m[u], extra], won[u], 180)
            what = ((grid[v] - center) / scale)[:, :, :n]
            q[keep] = expit((m[v] @ beta[:-n])[:, None] + what @ beta[-n:])
    np.testing.assert_array_equal(hits, 1)
    sign = z["sign"][ix]

    def shift(p):
        return (finish + sign * (p - direct) * 0.5).clip(0.001, 0.999)

    w = probs["challenge"]
    val = (price * w).sum(1)
    a = np.where(sign > 0, direct, 1 - direct)
    b = np.where(sign > 0, val, 1 - val)
    bank = dict(
        finish=finish,
        matched=a,
        path=b,
        blend=(finish + a) * 0.5,
        integrated=(finish + b) * 0.5,
        pooled=shift((pooled * w).sum(1)),
        immediate=shift((price[:, [0, 1, 2, 0, 0]] * w).sum(1)),
    )
    for key, f in probs.items():
        bank[key] = shift((price * f).sum(1))
    for key, onset, which, bins in [
        ("timing", w, probs["material"], [1, 3]),
        ("no_early_role", w, probs["material"], [1]),
        ("no_late_role", w, probs["material"], [3]),
        ("direction", probs["material"], w, [1, 3]),
    ]:
        q = onset.copy()
        for k in bins:
            part = slice(k, k + 2)
            q[:, part] = onset[:, part].sum(1, keepdims=True) * which[:, part] / which[:, part].sum(1, keepdims=True)
        np.testing.assert_allclose(q.sum(1), 1.0)
        bank[key] = shift((price * q).sum(1))
    return ix, bank, probs


def alerts(z, ix, y, forecasts, s, rows):
    for key, p in forecasts.items():
        for threshold in (0.06, 0.10, 0.15):
            g = np.flatnonzero(p[:, 3] >= threshold)
            if not len(g):
                continue
            v = ix[g]
            g = g[first(z["r"][v], z["tick"][v], -v)]
            j = ix[g]
            true = y[j] == 3
            if key == "route" and s == "strict" and threshold == 0.15:
                for taken in [true, ~true]:
                    g0 = g[taken]
                    b = g0[np.argmax(p[g0, 3] - forecasts["challenge"][g0, 3])]
                    t = ix[b]
                    print(
                        "alert example",
                        z["kills"][t],
                        z["frame"]["map"].iat[t],
                        z["frame"]["round"].iat[t],
                        z["when"][t],
                        y[t],
                        z["helper"][t],
                        z["frame"].win.iat[t],
                        p[b, 3],
                        forecasts["challenge"][b, 3],
                    )
            rows.append(
                dict(
                    split=s,
                    task="alert",
                    scope=f"first{threshold:.2f}",
                    model=key,
                    n=len(g),
                    rounds=np.unique(z["r"][ix]).size,
                    obs=true.mean(),
                    mean=p[g, 3].mean(),
                    hits=true.sum(),
                    false=(~true).sum(),
                    early=(y[j] == 1).sum(),
                    repeat=np.isin(y[j], [2, 4]).sum(),
                    median_lead=np.median(z["when"][j[true]]) / 64 if true.any() else np.nan,
                )
            )
    if s == "strict":
        p = forecasts["challenge"][:, 3]
        for k in np.argsort(-p)[:2]:
            j = ix[k]
            print(
                "call",
                z["kills"][j],
                z["frame"]["map"].iat[j],
                z["frame"]["round"].iat[j],
                z["when"][j],
                y[j],
                z["frame"].win.iat[j],
                p[k],
                forecasts["earlier"][k, 3],
                forecasts["peer"][k, 3],
                forecasts["tree"][k, 3],
            )


def main():
    z = read()
    raw, control = predictors(z)
    y = classes(z)
    print("active outcomes", np.bincount(y[z["active"]]), control.shape, flush=True)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank, forecasts = panel(z, s, raw, control, y)
        scopes = dict(all=np.arange(len(ix)), first=first(z["r"][ix], z["tick"][ix], -ix))
        if s == "strict":
            scopes.update(
                pre=np.flatnonzero(~z["plant"][ix]),
                post=np.flatnonzero(z["plant"][ix]),
                replaceable=np.flatnonzero(z["sub"][ix]),
            )
        tasks = dict(win=(z["frame"].win.to_numpy(float), bank))
        for index, key in enumerate(["instant", "early_repeat", "delayed", "late_repeat"], start=1):
            tasks[key] = (y == index, {k: a[:, index] for k, a in forecasts.items()})
        for key, (truth, models) in tasks.items():
            for scope, g in scopes.items():
                if scope != "all" and key in ("early_repeat", "late_repeat"):
                    continue
                tests = (
                    [
                        ("finish", "challenge"),
                        ("matched", "path"),
                        ("blend", "integrated"),
                        ("immediate", "challenge"),
                        ("pooled", "challenge"),
                    ]
                    if key == "win"
                    else []
                )
                tests.extend([("material", "challenge"), ("earlier", "challenge"), ("peer", "challenge")])
                if scope in ("all", "first"):
                    tests.extend(
                        [("challenge", "route"), ("rotated", "route"), ("route", "tree"), ("challenge", "tree")]
                    )
                if key == "win" and scope == "all":
                    tests.extend(
                        [("finish", "integrated"), ("finish", "matched"), ("finish", "tree"), ("finish", "pooled")]
                    )
                if key == "win" and scope in ("all", "first"):
                    tests.extend([(k, "challenge") for k in ["timing", "direction", "no_early_role", "no_late_role"]])
                start = len(rows)
                evaluate(
                    rows,
                    s,
                    "kill",
                    scope,
                    z["frame"].iloc[ix[g]].reset_index(drop=True),
                    truth[ix[g]].astype(float),
                    {k: a[g] for k, a in models.items()},
                    tests,
                    np.ones(len(g)),
                    task=key,
                )
                result = rows[start]
                if scope == "all":
                    print(
                        s,
                        key,
                        len(g),
                        *(round(result[k], 8) for k in ["base", "score", "gain", "low", "high"]),
                        flush=True,
                    )
        alerts(z, ix, y, forecasts, s, rows)
    pd.DataFrame(rows).to_csv(OUT / "magnoliavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
