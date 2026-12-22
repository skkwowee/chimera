"""Aragonite. When the nearest defender falls, is a trade still possible?

Development spectator forecasts, Anglesite's 7,201 injury readings at
wound +250 ms. A threatened site is selected once from live T route
distances, giving a live C4 carrier extra weight. Name the nearest CT
by route to that site, breaking ties by slot. Anchor denotes this
proxy, never a verified assignment. Predict whether that player falls
in the next six seconds (any cause through round end), then whether
another CT kills that T killer strictly later within 1.5 seconds and
by round end. A non-T kill counts as a loss without a trade. Keep
all short rounds, including those ending before a trade is possible.

Primary strict T win Brier for chain versus flat. Both integrate
Anglesite probabilities over the same 100 scenarios through wound +2s
(two duelists and at most the first other loss on each side). Each law
collapses exactly to the original 16 states. Conditional on a branch
taking out the named anchor, its loss is certain. Other branches still
permit subsequent losses, including a second non-duelist. Chain routes
T win through all three possible anchor outcomes using shared slopes.
Flat ignores that intermediate forecast. Direct fits the same current
features without survival branching. Trade is trained among actual
losses with an available CT teammate at the reading. Held forecasts
never use observed casualties. Given is retrospective only, supplying
the true anchor outcome at the last pricing step.

Within the added local block, still removes projection, earlier rewinds
aim, dark removes all sight and alignment interactions, solo removes
backup detail, frozen keeps the CT reserves and T pressure fixed across
states, mute removes estimated reports, and ear rotates reports among
living players. These controls do not change the underlying casualty law
or baseline resources. Uniform allocates other losses equally, swap
rotates assigned odds among live alternatives, and ct_only restores the
original assignments only for defenders. In these assignment controls
even the fitted prices stay fixed. Equal weight per reading or first
eligible clock per round. Confidence intervals resample series at fixed
fits. Strict excludes event, both teams and map. Teams relaxes the map
restriction. Maps excludes only map. No reserves, no live advice.
Exploratory link adds interaction terms to the trade head only, using
pre-loss CT sight toward each hypothesized T casualty. Wrong_link
moves those lines to another living T. Descriptive rows compare CT
support sight toward the eventual killer before the death, available
only in hindsight. Discordant requires different visibility to that
killer and a rotated living T. Early is through wound +2 s. Other
counts no such sight. Intervals give trade rate differences. Alert
lead is measured to the anchor loss. Other in alert rows counts missed
calls where the anchor died with the other trade outcome.
Sight, flash, smoke and report estimates cannot establish perception,
intent, communication or causation. The clocks can overlap.
"""

import time

import numpy as np
import pandas as pd
from anglesiteevent16 import FILE
from anglesitevalue16 import (
    OUT,
    SLOT,
    degrees,
    earliest,
    expand,
    expansion,
    fit,
    groups,
    inputs,
    intervals,
    logistic,
    prices,
    rotate,
    setup,
    transfer,
)
from scipy.special import expit

HORIZON = 384
MODES = ("full", "solo", "dark", "frozen", "still", "earlier", "mute", "ear")


def anchor(z):
    n = len(z["r"])
    with np.load(FILE) as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(z[k], f[k])
        hold = f["item"][:, :, 0]
    v = z["live"]
    reach = np.exp(-z["dist"][:, 1] / 800)
    press = (reach[:, :, :5] * (v[:, :5] + 2 * hold[:, :5])[:, None]).sum(2)
    site = press.argmax(1)
    i = np.arange(n)
    path = z["dist"][i, 1, site]
    target = 5 + np.where(v[:, 5:], path[:, 5:], 1e9).argmin(1)
    assert v[i, target].all()
    z.update(
        hold=hold,
        target=target,
        site=site,
        margin=np.abs(press[:, 0] - press[:, 1]),
        backup=v[:, 5:].sum(1) > 1,
        duelist=(z["i"] == target) | (z["j"] == target),
    )


def outcome(z):
    """Labels only, round-specific death join including killer's fate."""
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    dead = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    key = dead[:, 0] * 10 + dead[:, 3]
    idx = np.argsort(key)
    assert np.diff(key[idx]).min() > 0
    want = z["r"][:, None] * 10 + SLOT
    j = idx[np.searchsorted(key[idx], want).clip(max=len(key) - 1)]
    src = np.where(key[j] == want, dead[j, 2], -1).astype(int)
    lag = np.where(key[j] == want, dead[j, 1] - z["tick"][:, None], 999999)
    np.testing.assert_array_equal(lag, z["lag"])
    i = np.arange(len(lag))
    a = z["target"]
    killer = src[i, a]
    death = lag[i, a]
    loss = (death <= HORIZON) & (death <= z["last"])
    t = lag[i, killer]
    ct = src[i, killer]
    trade = (
        loss & (killer >= 0) & (killer < 5) & (t > death) & (t <= death + 96) & (t <= z["last"]) & (ct >= 5) & (ct != a)
    )
    assert (z["backup"] | ~trade).all()
    assert (death > 0).all()
    z.update(death=death, loss=loss, trade=trade, outcome=loss + trade.astype(int), killer=killer, answer=ct, reply=t)
    return dict(loss=loss, trade=trade, untraded=loss & ~trade, anchor=np.eye(3)[z["outcome"]], win=z["win"])


def local(z, rem, mode):
    """Recalculate supporting CT coverage of each attacking lane."""
    n, m = rem.shape[:2]
    i = np.arange(n)
    a = z["target"]
    x = z["cur"]
    v = z["live"]
    anchor = a[:, None] == SLOT
    site = z["site"]
    path = z["dist"][i, 1, site]
    now = np.exp(-path / 750)
    proj = path if mode == "still" else 0.5 * (path + z["dist"][i, 2, site])
    near = np.exp(-proj / 750)
    dist = np.linalg.norm(x[:, :, :3] - x[i, a, None, :3], axis=2)
    vicinity = np.exp(-dist / 530)
    live = rem if mode != "frozen" else np.broadcast_to(v[:, None], rem.shape)
    foe = live[:, :, :5]
    backup = live[:, :, 5:] * (~anchor[:, None, 5:])
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    angle = z["aim"]
    if mode == "earlier":
        alt = x.copy()
        alt[:, :, 3:5] = z["old"][:, :, 3:5]
        angle = degrees(alt)
    open_ = z["seen"] & (mode != "dark")
    aim = np.exp(-angle / 10) * (mode != "dark")
    response = aim * (0.30 + 0.70 * ready[:, :, None])
    reticle = (0.23 + 0.77 * response) * open_
    recent = np.exp(-z["since"] / 8)
    threat = reticle[i, :5, a]
    reply = reticle[i, a, :5]
    hearing = z["reports"]
    if mode == "ear":
        hearing = hearing[i[:, None], rotate(v)]
    turns = hearing[..., 4].max(3)
    cue = hearing[..., 1].sum(3)
    if mode == "mute":
        cue *= 0
        turns *= 0
    own = x[i, a]
    anchor_stats = np.column_stack(
        [
            z["margin"],
            z["duelist"],
            z["backup"],
            near[i, a],
            own[:, 5] / 100,
            ready[i, a],
            own[:, 14] > 0,
            recent[i, a],
            cue[i, a],
            turns[i, a],
        ]
    )
    f = [np.broadcast_to(h[:, None], (n, m)) for h in anchor_stats.T]
    lost = rem[i, :, a] == 0
    chase = foe * vicinity[:, None, :5]
    attack = foe * near[:, None, :5]
    exposed = foe * threat[:, None]
    exposed_all = foe * aim[i, :5, a][:, None]
    watched = foe * reply[:, None]
    pressure = attack.sum(2)
    f.extend(
        [
            lost,
            chase.max(2),
            chase.sum(2),
            pressure,
            attack.max(2),
            (attack * z["hold"][:, None, :5]).sum(2),
            exposed.max(2),
            exposed.sum(2),
            watched.max(2),
            exposed_all.max(2),
            (foe * (near - now)[:, None, :5]).sum(2),
            (exposed * (1 - watched)).max(2),
            lost * pressure,
        ]
    )
    if mode != "solo":
        reserves = backup * near[:, None, 5:]
        close = backup * vicinity[:, None, 5:]
        gun = backup * z["support"][:, None, 5:]
        # For each remaining T, find CT backup aligned with the SAME T.
        lanes = reticle[:, 5:, :5]
        cover = np.maximum.reduce([backup[:, :, j, None] * lanes[:, None, j, :] for j in range(5)])
        next_ct = reserves.max(2)
        shared = (cover * exposed).max(2)
        watch = (cover * foe).max(2)
        f.extend(
            [
                reserves.sum(2),
                next_ct,
                close.max(2),
                close.sum(2),
                watch,
                shared,
                (gun * near[:, None, 5:]).max(2),
                (backup * (near - now)[:, None, 5:]).sum(2),
                pressure * (1 - next_ct),
                next_ct * lost,
                (exposed * (1 - cover)).max(2),
                (cover * chase).max(2),
                (cover * watched).max(2),
                (reserves * recent[:, None, 5:]).max(2),
                (reserves * cue[:, None, 5:, 1]).max(2),
                (reserves * cue[:, None, 5:, 0]).max(2),
                (reserves * turns[:, None, 5:].max(3)).max(2),
            ]
        )
    result = np.stack(f, 2).astype("f")
    assert np.isfinite(result).all()
    return result, lost


def link(z, rem, lost):
    """Pre-casualty CT witnesses of each T, gated by both falling."""
    i = np.arange(len(lost))
    v = z["live"]
    a = z["target"]
    sight = z["seen"]
    ally = v & (SLOT >= 5) & (a[:, None] != SLOT)
    cover = sight[:, :, :5] & ally[:, :, None]
    any_cover = cover.any(1)
    aligned = (cover * np.exp(-z["aim"][:, :, :5] / 10)).max(1)
    threat = sight[i, :5, a] * (0.25 + 0.75 * np.exp(-z["aim"][i, :5, a] / 10))
    likely = np.exp(-np.linalg.norm(z["cur"][:, :5, :3] - z["cur"][i, a, None, :3], axis=2) / 550)
    result = {}
    dying = v[:, None, :5] & (rem[:, :, :5] == 0)
    for key, slot in [("link", np.broadcast_to(np.arange(5), aligned.shape)), ("wrong_link", rotate(v)[:, :5])]:
        exposed = any_cover[i[:, None], slot]
        ready = aligned[i[:, None], slot]
        pair = dying & lost[:, :, None]
        result[key] = np.stack(
            [
                pair.any(2),
                (pair * threat[:, None]).max(2),
                (pair * exposed[:, None]).max(2),
                (pair * ready[:, None]).max(2),
                (pair * threat[:, None] * ready[:, None]).max(2),
                (pair * likely[:, None] * exposed[:, None]).max(2),
                (dying * ready[:, None]).max(2),
                (dying * threat[:, None] * exposed[:, None]).max(2),
            ],
            2,
        ).astype("f")
    return result


def branch(z, cv, state, extra, raw, lost, direct=False, links=None):
    """All observed casualty indices below select training inputs only."""
    n = len(z["r"])
    i = np.arange(n)
    sign = 2 * (z["j"] < 5) - 1
    budget = z["budget"]
    if direct:
        state = state[:, :1, :0]
        extra = extra[:, :1]
        raw = raw[:, :1]
        lost = lost[:, :1]
        code = np.zeros(n, int)
    else:
        code = z["first"]
    force = lost[i, code]
    assert not (force & ~z["loss"]).any()
    fixed = state[i, code]
    matter = extra[i, code]
    detail = raw[i, code].astype(float)
    won = z["win"] ^ (sign < 0)
    y = z["outcome"]
    eligible = z["loss"] & z["backup"]
    cond = 3 * sign[:, None] * (y[:, None] == np.arange(1, 3))
    q = np.zeros((*state.shape[:2], 6))
    test = {k: np.empty_like(q) for k in links or {}}
    for tr, te in zip(*cv, strict=True):

        def normalize(x, sub, amount):
            train = x[sub]
            mu = train.mean(0)
            scale = train.std(0).clip(0.025)
            return lambda h: amount * ((h - mu) / scale).clip(-5, 5)

        base = normalize(budget, tr, 1)(budget)
        cash = normalize(matter, tr, 0.50)
        place = normalize(detail, tr, 1.0)
        before = np.c_[base, fixed, cash(matter)]
        current = np.concatenate(
            [np.broadcast_to(base[te, None], (*state[te].shape[:2], base.shape[-1])), state[te], cash(extra[te])], 2
        )
        learn = place(detail)
        held = place(raw[te])
        # Wounded-side orientation matches Anglesite for actual round wins.
        # Switch baseline signs for CT anchor risk, always in T orientation.
        x = np.c_[np.ones(n), before, 0.23 * learn * sign[:, None]]
        a = np.concatenate([np.ones((*current.shape[:2], 1)), current, 0.23 * held * sign[te, None, None]], 2)
        beta = logistic(x[tr], won[tr], penalty=100)
        flat = expit((a @ beta) * sign[te, None])
        gamma = logistic(np.c_[x[tr], cond[tr]], won[tr], penalty=100)
        res = (a @ gamma[:-2]) * sign[te, None]
        win = expit(res[:, :, None] + np.r_[0, 3 * gamma[-2:]])
        risk = np.c_[np.ones(n), sign, before * sign[:, None], 0.86 * learn]
        xa = np.concatenate(
            [
                np.ones((*current.shape[:2], 1)),
                np.broadcast_to(sign[te, None, None], (*current.shape[:2], 1)),
                current * sign[te, None, None],
                0.86 * held,
            ],
            2,
        )
        later = tr & ~force
        death = expit(xa @ logistic(risk[later], z["loss"][later], penalty=100))
        death = np.where(lost[te], 1.0, death)
        killed = tr & eligible
        back = expit(xa @ logistic(risk[killed], z["trade"][killed], penalty=125))
        back *= z["backup"][te, None]
        fate = np.stack([1 - death, death * (1 - back), death * back], 2)
        chain = (fate * win).sum(2)
        given = (win * (y[te, None, None] == np.arange(3))).sum(2)
        q[te] = np.concatenate([fate, np.stack([chain, flat, given], 2)], 2)
        for k, out in test.items():
            sample = links[k][i, code].astype(float)
            scale = normalize(sample, killed, 0.65)
            coeff = logistic(np.c_[risk[killed], scale(sample[killed])], z["trade"][killed], penalty=125)
            d = risk.shape[1]
            r = expit(xa @ coeff[:d] + scale(links[k][te]) @ coeff[d:]) * z["backup"][te, None]
            fate = np.stack([1 - death, death * (1 - r), death * r], 2)
            chain = (fate * win).sum(2)
            out[te] = np.concatenate([fate, np.stack([chain, flat, given], 2)], 2)
    for entry in [q, *test.values()]:
        np.testing.assert_allclose(entry[:, :, :3].sum(2), 1)
        assert np.isfinite(entry).all() and entry.min() >= 0 and entry.max() <= 1
    if test:
        return q, test
    return q


def weights(z, cv, x, s):
    n = len(z["r"])
    live = z["available"]
    uniform = np.broadcast_to((live / live.sum(2, keepdims=True).clip(1))[:, :, None, :], (n, 2, 4, 4))
    p = fit(z, x, cv, "full")
    swap = np.take_along_axis(p, z["lookup"][:, :, None, :], axis=3)
    ct = np.where((z["role"] >= 5)[:, :, None, None], p, uniform)
    t = np.where((z["role"] < 5)[:, :, None, None], p, uniform)
    return {k: expand(z, s, a) for k, a in dict(chain=p, uniform=uniform, swap=swap, ct_only=ct, t_only=t).items()}


def compare(z, cv, s, b, e, w):
    prev, direct = prices(z, cv, z["truth"], z["basic"], z["access"])
    old = (prev * z[s][:, :, None]).sum(1)
    price, _ = prices(z, cv, z["first"], b, e)
    original, mixed = transfer(z, s, prev, price, old)
    return dict(
        anglesite=(w * price[:, :, 1]).sum(1),
        anglesite_mix=(w * mixed[:, :, 1]).sum(1),
        prior_direct=direct[:, 1],
        orpiment=original[:, 1],
        fractional=old[:, 1],
    )


def collect(pred, key, q):
    pred["anchor"][key] = q[:, :3]
    pred["loss"][key] = 1 - q[:, 0]
    pred["untraded"][key] = q[:, 1]
    pred["trade"][key] = q[:, 2]
    pred["win"][key] = q[:, 3]
    if key == "chain":
        pred["win"]["flat"] = q[:, 4]
        pred["win"]["given"] = q[:, 5]
    if key == "direct":
        pred["win"]["direct_chain"] = q[:, 3]
        pred["win"]["direct"] = q[:, 4]


def score(z, obs, pred, s, rows):
    n = len(z["r"])
    idx = np.arange(n)
    elig = z["backup"] & ~z["duelist"]
    early = earliest(z, np.ones(n, bool))
    scope = {"all": idx, "first": early, "other": idx[elig]}
    for task, y in obs.items():
        cost = {k: ((v - y) ** 2).reshape(n, -1).sum(1) for k, v in pred[task].items()}
        keys = [k for k in cost if k != "chain"]
        diff = np.column_stack([cost[k] - cost["chain"] for k in keys])
        for tag, ix in scope.items():
            if tag == "other" and task not in ("untraded", "win"):
                continue
            rr = intervals(z["frame"].iloc[ix], np.ones(len(ix)), diff[ix])
            for j, k in enumerate(keys):
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        scope=tag,
                        model="chain",
                        ref=k,
                        n=len(ix),
                        score=cost["chain"][ix].mean(),
                        base=cost[k][ix].mean(),
                        gain=diff[ix, j].mean(),
                        expected=pred[task]["chain"][ix].mean() if y.ndim == 1 else None,
                        observed=y[ix].mean() if y.ndim == 1 else None,
                        **{label: data[j] for label, data in rr.items()},
                    )
                )


def alerts(z, obs, pred, s, rows):
    for name, cuts in [("untraded", [0.45, 0.6, 0.75]), ("trade", [0.075, 0.10, 0.15])]:
        high = pred[name]["chain"]
        y = obs[name]
        for cut in cuts:
            ix = earliest(z, high >= cut)
            if not len(ix):
                continue
            right = ix[y[ix]]
            wrong = ix[~y[ix]]
            lead = z["death"][right] / 64
            rows.append(
                dict(
                    split=s,
                    scope="first_crossing",
                    task=name,
                    model="chain",
                    n=len(ix),
                    cut=cut,
                    eligible=len(np.unique(z["r"])),
                    expected=high[ix].mean(),
                    observed=y[ix].mean(),
                    hits=len(right),
                    misses=len(wrong),
                    lead_s=np.median(lead) if len(lead) else None,
                    one=(lead >= 1).sum(),
                    other=(z["loss"][wrong]).sum(),
                    T_win=z["win"][ix].mean(),
                )
            )
            if s != "strict" or cut not in (0.60, 0.10):
                continue
            for sub in [right, wrong]:
                if not len(sub):
                    continue
                sub = sub[z["backup"][sub] & ~z["duelist"][sub]]
                if not len(sub):
                    continue
                k = sub[high[sub].argmax()]
                f = z["frame"].iloc[k]
                print(
                    "example",
                    name,
                    bool(y[k]),
                    f["pair"],
                    f["map"],
                    f["round"],
                    z["tick"][k],
                    int(z["target"][k]),
                    high[k],
                    z["outcome"][k],
                    z["death"][k] / 64,
                    z["reply"][k] / 64,
                    z["killer"][k],
                    z["answer"][k],
                    z["win"][k],
                    flush=True,
                )


def observed(z, rows):
    """Retrospective only. The future killer is unknown at the clock."""
    i = np.arange(len(z["r"]))
    a = z["target"]
    killer = z["killer"].clip(min=0)
    possible = z["loss"] & (z["killer"] >= 0) & (killer < 5) & z["backup"]
    peer = rotate(z["live"])[i, killer]
    ally = z["live"] & (SLOT >= 5) & (a[:, None] != SLOT)
    actual = (z["seen"][i, :, killer] & ally).any(1)
    wrong = (z["seen"][i, :, peer] & ally).any(1)
    code = pd.factorize(z["frame"].series)[0]
    count = code.max() + 1
    boot = np.random.default_rng(16).multinomial(count, np.full(count, 1 / count), size=10000)

    def avg(use):
        num = np.bincount(code, use * z["trade"])
        den = np.bincount(code, use)
        return (boot @ num) / np.maximum(boot @ den, 1)

    for phase, g in [("early", z["death"] <= 112), ("later", z["death"] > 112)]:
        for kind, h in [("clear", possible), ("discordant", possible & (actual != wrong))]:
            x = h & g & actual
            y = h & g & ~actual
            lo, hi = np.quantile(avg(x) - avg(y), [0.025, 0.975])
            rows.append(
                dict(
                    split="descriptive",
                    scope=phase,
                    task="trade",
                    model=kind,
                    n=x.sum(),
                    hits=z["trade"][x].sum(),
                    observed=z["trade"][x].mean(),
                    other=y.sum(),
                    other_hits=z["trade"][y].sum(),
                    other_rate=z["trade"][y].mean(),
                    series_low=lo,
                    series_high=hi,
                )
            )
    for band in ["all", "first"]:
        ix = i if band == "all" else earliest(z, np.ones(len(i), bool))
        for j, name in enumerate(("lived", "untraded", "trade")):
            sub = ix[z["outcome"][ix] == j]
            rows.append(
                dict(
                    split="descriptive",
                    scope=band,
                    task="win",
                    model=name,
                    n=len(sub),
                    hits=z["win"][sub].sum(),
                    observed=z["win"][sub].mean(),
                )
            )


def run(modes=MODES, splits=("strict", "teams", "maps")):
    start = time.monotonic()
    d, z = setup()
    anchor(z)
    obs = outcome(z)
    b, e, m = expansion(z)
    m = m.astype("f")
    x = inputs(z)["full"]
    rows = []
    observed(z, rows)
    laws = {}
    panel = dict(groups(d, z))
    for s in splits:
        cv = panel[s]
        laws[s] = weights(z, cv, x, s)
    all_pred = {}
    for s in splits:
        cv = panel[s]
        pred = {k: {} for k in obs}
        pred["win"].update(compare(z, cv, s, b, e, laws[s]["chain"]))
        all_pred[s] = pred
        print(s, "setup", round(time.monotonic() - start, 1), flush=True)
    for mode in modes:
        raw, lost = local(z, m, mode)
        links = link(z, m, lost) if mode == "full" else None
        for s in splits:
            if s != "strict" and mode not in ("full", "solo", "mute", "ear"):
                continue
            cv = panel[s]
            law = laws[s]
            pred = all_pred[s]
            q = branch(z, cv, b, e, raw, lost, links=links)
            if mode == "full":
                q, tests = q
                for k, p in tests.items():
                    collect(pred, k, (p * law["chain"][:, :, None]).sum(1))
                del tests, p
                for k, w in law.items():
                    collect(pred, k, (q * w[:, :, None]).sum(1))
                collect(pred, "direct", branch(z, cv, b, e, raw, lost, direct=True)[:, 0])
            else:
                collect(pred, mode, (q * law["chain"][:, :, None]).sum(1))
            print(s, mode, round(time.monotonic() - start, 1), flush=True)
        del raw, lost
    for s in splits:
        pred = all_pred[s]
        score(z, obs, pred, s, rows)
        alerts(z, obs, pred, s, rows)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "aragonitevalue.csv", index=False, float_format="%.10g")
    print(
        frame.query("split=='strict' and task in ['win','untraded'] and scope=='all'")
        .iloc[:, :15]
        .to_string(index=False)
    )
    print("elapsed", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
