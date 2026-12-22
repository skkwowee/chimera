"""Nectar. Does pricing HP direction and conversion improve Magnolia?

Before scoring: strict development T-win Brier at all eligible gun kills.
Start at the same Jasmine Finish and add half a conditional minus matched
direct win estimate. Compare against Magnolia Challenge reproduced below.
All training uses eligible events from legal training rounds. Held prices
are integrated over forecast events, never conditioned on actual futures.
No held forecast enters training. Series intervals condition on these
predictions. The four development refits overlap.

Identify the earliest tick with opposing firearm HP damage involving the
current killer, through +128. Ignore intervening activity and stop at round
end. Collapse pellets on one directed edge. Distinct ties are null. Choose
an opponent from the pause-time live roster, estimate the
direction and whether that shooter kills the same target by +128, including
on the contact tick. 'Quiet' means that opponent did not discharge a
firearm in the last 32 ticks through the kill. This neither requires a new
fight nor implies perception. Both teams and the killer are live at the
pause. No restrictions on duration, unobserved future events or survival.

Conditional and direct win models use the same Access, Challenge and
aggregate pair features. Pair choice is normalized over living candidates.
Pair features include possible sight, aim, readiness, movement, recent
gunfire, footsteps and damage, plus Camellia's projected ray estimates.
Static geometry and movement assumptions can miss effective positions and
smoke. These are spectator associations. Wrong rotates opponent-choice
weights only, keeping opportunity and directional conversion prices. Pooled
omits quiet status in pricing. Matched replaces the HP label with Magnolia
trade and repeat labels and uses the expanded direct model.

Exploratory checks after the primary. Fresh restricts to kills where no
living opponent fired in the last 32 ticks. Mixed has both quiet and
firing rivals. Transition uses pooled prices on mixed clocks only and
retains Challenge otherwise. Named nominates the most likely quiet rival to
deal first HP and kill the shooter by tick 128, at the first clock above
threshold each round. HP and lethal leads are separate. Compare a binary
logit per eligible pair with the same player, stock and aggregate terms.
The initial lighter binary check used only 12 pooled geometry terms with
player state. The final binary refit receives the full incidence design.
Score each model's top name, and on fixed Nectar calls count hits for
nearest quiet and strongest aimed quiet rivals. Hidden means no estimated
current view of the shooter by a quiet rival. All these checks remain
descriptive, and high risk does not imply a deliberate reaction.
"""

import numpy as np
import pandas as pd
from magnoliavalue16 import OUT, classes, design, evaluate, exposure, first, fit, hazard, intercept, predictors, read
from redbudcue16 import identity
from scipy.special import expit


def outcomes(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["r"])
    h = np.full(n, -1)
    incoming = np.zeros(n, bool)
    finish = np.zeros(n, bool)
    age = np.full(n, 129)
    lethal = np.full(n, 129)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for k in np.flatnonzero(z["active"]):
        _, tick, src, dst, gun, kind, hp = ev[lo[k] : hi[k]].T
        a = z["i"][k]
        dt = tick - z["tick"][k]
        valid = (
            (dt > 0)
            & (dt <= 128)
            & (gun > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
            & ((src == a) | (dst == a))
        )
        hurt = valid & (kind == 0) & (hp > 0)
        t = dt[hurt].min(initial=129)
        age[k] = t
        pairs = np.unique((src * 10 + dst)[hurt & (dt == t)])
        if len(pairs) != 1:
            continue
        i, j = divmod(pairs[0], 10)
        h[k] = j if i == a else i
        assert z["ok"][k, h[k]]
        incoming[k] = j == a
        lethal[k] = dt[valid & (kind == 1) & (src == i) & (dst == j) & (dt >= t)].min(initial=129)
        finish[k] = lethal[k] <= 128
    quiet = z["pulse"][:, 0, :, 0] == 0
    now = quiet[np.arange(n), h.clip(0)]
    label = np.where(h < 0, 0, 1 + incoming * 4 + now * 2 + finish)
    print("outcomes", np.bincount(label[z["active"]]), "ties", ((h < 0) & (age <= 128)).sum(), flush=True)
    return dict(
        ok=z["ok"],
        yes=h >= 0,
        outcome=h,
        incoming=incoming,
        finish=finish,
        quiet=quiet,
        lag=age,
        label=label,
        lethal=lethal,
    )


def links(z):
    x = z["x"][:, 1]
    old = z["x"][:, 0]
    n = len(x)
    row = np.arange(n)
    i = z["i"]
    a = row, i
    g = z["geom"][:, 1]
    h = z["geom"][:, 0]
    fr = g[row, :, i]
    to = g[a]
    delta = x[:, :, :3] - x[a][:, None, :3]
    distance = np.linalg.norm(delta, axis=-1).clip(min=1)
    step = x[:, :, :3] - old[:, :, :3]
    move = ((delta * step).sum(2) / distance).clip(-65, 65)
    push = ((delta * step[a][:, None]).sum(2) / distance).clip(-65, 65)
    ready = (z["weapon"][:, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    allies = (x[:, :, 5] > 0) & ~z["ok"] & (np.arange(10) != i[:, None])
    threat = (g[:, :, :, 6] * ready[:, :, None] * allies[:, :, None]).max(1)
    nav = z["nav"]
    now = z["pulse"][:, 0]
    static = np.stack(
        [
            fr[:, :, 0],
            fr[:, :, 1],
            fr[:, :, 2],
            fr[:, :, 3],
            to[:, :, 3],
            fr[:, :, 4],
            to[:, :, 4],
            fr[:, :, 6],
            to[:, :, 6],
            fr[:, :, 6] * ready,
            to[:, :, 6] * ready[a][:, None],
            threat,
            fr[:, :, 6] * (1 - threat),
            x[:, :, 5] / 100,
            x[:, :, 7] / 5000,
            ready,
            x[:, :, 14] > 0,
        ],
        2,
    )
    route = np.stack(
        [
            nav[:, :, 0],
            nav[:, :, 1],
            nav[:, :, 2],
            nav[:, :, 3],
            nav[:, :, 4],
            nav[:, :, 5],
            nav[:, :, 0] * (1 - fr[:, :, 3]),
            move,
            push,
            h[row, :, i, 6],
            h[row, i, :, 6],
        ],
        2,
    )
    cues = np.stack(
        [
            now[:, :, 0],
            now[:, :, 3],
            now[:, :, 5],
            now[:, :, 6],
            now[:, :, 7],
            now[:, :, 8],
            now[:, :, 0] * nav[:, :, 4],
            now[:, :, 3] * nav[:, :, 4],
        ],
        2,
    )
    full = np.concatenate([static, route, cues], axis=2).astype(float)
    mat = np.c_[
        x[a][:, 5] / 100,
        x[a][:, 7] / 5000,
        ready[a],
        x[a][:, 8].clip(0, 30),
        z["left"],
        z["right"],
        z["sign"],
        z["plant"],
    ]
    valid = z["ok"][:, :, None]
    aggregate = np.c_[(full * valid).max(1), (full * valid).sum(1)[:, :7]]
    return full, mat, aggregate


def paths(t, px, meta, u, v, engage):
    choose = identity(px, u, v, t)
    seen = np.flatnonzero(u & t["yes"])
    obs = np.c_[px[seen, t["outcome"][seen]], meta[seen]]
    tv = np.flatnonzero(v)
    rows, j = np.where(t["ok"][v])
    test = np.c_[px[tv[rows], j], meta[tv[rows]]]
    center = obs.mean(0)
    scale = obs.std(0).clip(0.05)
    obs = intercept(((obs - center) / scale).clip(-5, 5))
    test = intercept(((test - center) / scale).clip(-5, 5))
    incoming = t["incoming"][seen].astype(float)
    hit = expit(test @ fit(obs, incoming, 100))
    # Two heads for conversion, one for each predicted damage direction.
    lethal = t["finish"][seen].astype(float)
    quiet = t["quiet"][tv[rows], j]
    mass = choose[rows, j] * engage[rows]
    peer = np.broadcast_to(np.arange(10), choose.shape).copy()
    for n in range(2, 6):
        a, b = np.where(t["ok"][v] & (t["ok"][v].sum(1)[:, None] == n))
        peer[a, b] = np.roll(b.reshape(-1, n), 1, axis=1).ravel()
    wrong = choose[rows, peer[rows, j]] * engage[rows]
    result = np.zeros((2, len(tv), 9))
    result[:, :, 0] = 1 - engage
    personal = np.zeros_like(choose)
    for d, p in enumerate([1 - hit, hit]):
        train = incoming == d
        convert = expit(test @ fit(obs[train], lethal[train], 85))
        for c, q in enumerate([1 - convert, convert]):
            col = 1 + 4 * d + 2 * quiet + c
            np.add.at(result[0], (rows, col), mass * p * q)
            if d == 1 and c == 1:
                personal[rows, j] = mass * p * q * quiet
            np.add.at(result[1], (rows, col), wrong * p * q)
    np.testing.assert_allclose(result.sum(2), 1)
    np.testing.assert_allclose(personal.sum(1), result[0, :, 8])
    return result, personal


def terms(z, code):
    back = code >= 5
    out = (code > 0) & ~back
    convert = (code > 0) & (code % 2 == 0)
    quiet = (code % 4 == 3) | ((code > 0) & (code % 4 == 0))
    return np.c_[
        back,
        out,
        back * convert,
        out * convert,
        back * convert * (z["left"] == 1),
        out * convert * (z["right"] == 1),
        back * convert * z["plant"],
        out * convert * z["plant"],
        back * quiet,
        out * quiet,
        back * quiet * convert,
        out * quiet * convert,
    ].astype(float)


def panel(z, t, fields, s):
    raw, control, px, meta, agg = fields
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
    y = classes(z)
    win = {}
    prob = {}
    fitxy = np.c_[control, agg]
    contact = np.c_[raw["material"], agg]
    hits = np.zeros(len(ix))
    named = {k: np.zeros((len(ix), 10)) for k in ("nectar", "binary")}
    prior = exposure(z, y)
    priorgrid = np.stack([exposure(z, np.full(len(r), k)) for k in range(5)], 1)
    actual = terms(z, t["label"])
    grid = np.stack([terms(z, np.full(len(r), k)) for k in range(9)], 1)
    for train, test in zip(tr, te, strict=True):
        keep = test[ix]
        if not keep.any():
            continue
        assert not np.intersect1d(r[train], r[test]).size
        u = train & z["active"]
        v = test & z["active"]
        hits[keep] += 1

        def price(m, extra, cases, u=u, v=v):
            mean = extra[u].mean(0)
            scale = extra[u].std(0).clip(0.05)
            tx = (extra[u] - mean) / scale
            beta = fit(np.c_[m[u], tx], won[u], 180)
            k = len(mean)
            return expit((m[v] @ beta[:-k])[:, None] + ((cases[v] - mean) / scale) @ beta[-k:])

        m = intercept(design(control, u))
        base = expit(m[v] @ fit(m[u], won[u], 180))
        w = hazard(intercept(design(raw["challenge"], u)), y, u, v)
        old = (price(m, prior, priorgrid) * w).sum(1)
        m = intercept(design(fitxy, u))
        direct = expit(m[v] @ fit(m[u], won[u], 180))
        full = price(m, actual, grid)
        pooled = price(m, actual[:, :8], grid[:, :, :8])
        now = intercept(design(contact, u))
        eta = expit(now[v] @ fit(now[u], t["yes"][u].astype(float), 120))
        (branch, swapped), personal = paths(t, px, meta, u, v, eta)
        named["nectar"][keep] = personal
        aa, bb = np.where(t["ok"] & t["quiet"] & u[:, None])
        cc, dd = np.where(t["ok"][ix[keep]] & t["quiet"][ix[keep]])
        vv = ix[keep][cc]
        pxtrain = np.c_[px[aa, bb], meta[aa], contact[aa]]
        mean = pxtrain.mean(0)
        std = pxtrain.std(0).clip(0.05)
        tx = intercept(((pxtrain - mean) / std).clip(-5, 5))
        vx = intercept(((np.c_[px[vv, dd], meta[vv], contact[vv]] - mean) / std).clip(-5, 5))
        tag = ((t["label"][aa] == 8) & (t["outcome"][aa] == bb)).astype(float)
        named["binary"][np.flatnonzero(keep)[cc], dd] = expit(vx @ fit(tx, tag, 125))
        for key, p in [("nectar", branch), ("wrong", swapped)]:
            prob.setdefault(key, np.zeros((len(ix), 9)))[keep] = p

        def avg(val, p):
            return (val * p).sum(1)

        delta = avg(full, branch) - direct
        sign = z["sign"][v]
        outputs = dict(
            challenge=old - base,
            nectar=delta,
            wrong=avg(full, swapped) - direct,
            pooled=avg(pooled, branch) - direct,
            matched=avg(price(m, prior, priorgrid), w) - direct,
        )
        for key, a in outputs.items():
            win.setdefault(key, np.zeros(len(ix)))[keep] = (finish[keep] + sign * a * 0.5).clip(0.001, 0.999)
        for key, a in [("direct", direct), ("standalone", avg(full, branch))]:
            win.setdefault(key, np.zeros(len(ix)))[keep] = np.where(sign > 0, a, 1 - a)
    np.testing.assert_array_equal(hits, 1)
    win["finish"] = finish
    return ix, win, prob, named


def names(z, t, ix, bank, s, rows):
    y = t["label"][ix]
    name = t["outcome"][ix]
    eligible = t["ok"][ix] & t["quiet"][ix]
    r = z["r"][ix]
    tick = z["tick"][ix]
    b = np.arange(len(ix))
    me = z["i"][ix]
    incoming = z["geom"][ix, 1, :, me]
    gun = (z["weapon"][ix, 1] != "") & (z["x"][ix, 1, :, 8] > 0) & (z["x"][ix, 1, :, 9] == 0)
    aim = (0.02 + incoming[:, :, 4]) * (0.10 + incoming[:, :, 3]) * (0.25 + 0.75 * gun) * (0.25 + incoming[:, :, 0])
    nearby = np.where(eligible, incoming[:, :, 0], -1).argmax(1)
    focus = np.where(eligible, aim, -1).argmax(1)
    for key, p in bank.items():
        choice = p.argmax(1)
        top = p.max(1)
        assert not p[~eligible].any()
        for threshold in [0.15, 0.3]:
            k = np.flatnonzero(top >= threshold)
            if not len(k):
                continue
            k = k[first(r[k], tick[k], -ix[k])]
            hit = (y == 8) & (name == choice)
            g = k[hit[k]]
            lead = t["lag"][ix[g]]
            rows.append(
                dict(
                    split=s,
                    task="named",
                    scope=f"first{threshold:.2f}",
                    model=key,
                    n=len(k),
                    rounds=np.unique(r).size,
                    hits=len(g),
                    false=len(k) - len(g),
                    mean=top[k].mean(),
                    obs=hit[k].mean(),
                    two_choices=(eligible[k].sum(1) >= 2).sum(),
                    nearest=((y[k] == 8) & (name[k] == nearby[k])).sum(),
                    aim=((y[k] == 8) & (name[k] == focus[k])).sum(),
                    any_quiet=(y[k] == 8).sum(),
                    hp_after_32=(lead >= 32).sum(),
                    hp_after_64=(lead >= 64).sum(),
                    lethal_after_32=(t["lethal"][ix[g]] >= 32).sum(),
                    lethal_after_64=(t["lethal"][ix[g]] >= 64).sum(),
                )
            )
            if s == "strict" and key == "nectar" and threshold == 0.3:
                different = (choice != nearby) & (choice != focus)
                for flag in [hit, ~hit]:
                    group = k[flag[k] & different[k]]
                    if len(group):
                        w = group[np.argmax(top[group])]
                        j = ix[w]
                        print(
                            "named",
                            z["kills"][j],
                            z["frame"]["map"].iat[j],
                            z["frame"]["round"].iat[j],
                            choice[w],
                            nearby[w],
                            focus[w],
                            top[w],
                            name[w],
                            y[w],
                            t["lag"][j],
                            t["lethal"][j],
                            z["frame"].win.iat[j],
                        )
    chosen = bank["nectar"].argmax(1)
    actual = (y == 8) & (name == chosen)
    alternate = bank["binary"].argmax(1)
    for key, k in [
        ("all", b),
        ("multi", b[eligible.sum(1) >= 2]),
        ("hidden", b[(eligible & (incoming[:, :, 3] > 0)).sum(1) == 0]),
    ]:
        if not len(k):
            continue
        evaluate(
            rows,
            s,
            "kill",
            key,
            z["frame"].iloc[ix[k]].reset_index(drop=True),
            actual[k].astype(float),
            {name: a[k, chosen[k]] for name, a in bank.items()},
            [("binary", "nectar")],
            np.ones(len(k)),
            task="nominated",
        )
    k = b[eligible.any(1)]
    evaluate(
        rows,
        s,
        "kill",
        "binary_choice",
        z["frame"].iloc[ix[k]].reset_index(drop=True),
        ((y[k] == 8) & (name[k] == alternate[k])).astype(float),
        {name: a[k, alternate[k]] for name, a in bank.items()},
        [("binary", "nectar")],
        np.ones(len(k)),
        task="nominated",
    )


def main():
    z = read()
    t = outcomes(z)
    fields = (*predictors(z), *links(z))
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, win, prob, named = panel(z, t, fields, s)
        names(z, t, ix, named, s, rows)
        busy = (~t["quiet"][ix] & t["ok"][ix]).any(1)
        mixed = busy & (t["quiet"][ix] & t["ok"][ix]).any(1)
        win["transition"] = np.where(mixed, win["pooled"], win["challenge"])
        scopes = dict(all=np.arange(len(ix)), first=first(z["r"][ix], z["tick"][ix], -ix))
        if s == "strict":
            scopes.update(
                fresh=np.flatnonzero(~busy),
                mixed=np.flatnonzero(mixed),
                pre=np.flatnonzero(~z["plant"][ix]),
                post=np.flatnonzero(z["plant"][ix]),
            )
        tasks = {"win": (z["frame"].win.to_numpy(float), win)}
        for key, cols in [
            ("incoming", [5, 6, 7, 8]),
            ("quiet", [7, 8]),
            ("quiet_kill", [8]),
            ("conversion", [6, 8]),
            ("repeat", [2, 4]),
        ]:
            tasks[key] = (np.isin(t["label"], cols), {k: a[:, cols].sum(1) for k, a in prob.items()})
        for key, (truth, scores) in tasks.items():
            for scope, g in scopes.items():
                if key != "win" and scope not in ("all", "first"):
                    continue
                tests = (
                    [
                        ("challenge", "nectar"),
                        ("finish", "nectar"),
                        ("matched", "nectar"),
                        ("direct", "standalone"),
                        ("pooled", "nectar"),
                        ("wrong", "nectar"),
                    ]
                    if key == "win"
                    else [("wrong", "nectar")]
                )
                if key == "win" and scope == "all":
                    tests.extend([("challenge", "transition"), ("challenge", "pooled")])
                start = len(rows)
                evaluate(
                    rows,
                    s,
                    "kill",
                    scope,
                    z["frame"].iloc[ix[g]].reset_index(drop=True),
                    truth[ix[g]].astype(float),
                    {k: a[g] for k, a in scores.items()},
                    tests,
                    np.ones(len(g)),
                    task=key,
                )
                if scope == "all":
                    out = rows[start]
                    print(
                        s,
                        key,
                        len(g),
                        *(round(out[k], 8) for k in ["base", "score", "gain", "low", "high"]),
                        flush=True,
                    )
        if s == "strict":
            np.testing.assert_allclose(
                np.mean((win["challenge"] - z["frame"].win.to_numpy(float)[ix]) ** 2), 0.130089577, atol=1e-8
            )
            for b in np.argsort(-abs(win["challenge"] - win["nectar"]))[:5]:
                j = ix[b]
                print(
                    "case",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    t["lag"][j],
                    t["outcome"][j],
                    t["label"][j],
                    z["frame"].win.iat[j],
                    win["challenge"][b],
                    win["nectar"][b],
                )
    pd.DataFrame(rows).to_csv(OUT / "nectarvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
