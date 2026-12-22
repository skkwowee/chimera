"""Esseneite. After a missed shot, has the aligned opponent already died?

Development only, spectator. Issue at the end of every firearm report tick
with no opposing gun damage by that shooter. Require the last Refuge
injury anchor through this tick within five seconds and its latest pose
no older than eight ticks, with shooter and an opponent alive at the pose.
Open includes no further fire, deaths and early round endings. Conditional
recovers Kosmochlor's subset with a retry in ticks 1..15. Outcome is damage
to any opponent by that shooter on that first retry. The open forecast
multiplies P(retry) by each conditional fit. No realized delay at scoring.

Pair uses Kosmochlor's aim, prior damage, firing and recent kill model.
NoKill omits the actor kill history. Swapped substitutes just that history
from the closest surviving teammate, using self if none. Death flags the
best-aligned opponent at the pose dying by the miss, with interactions for
pose age and prior shot gap. Renew adds angles, threats and counts after
excluding all deaths through this tick. Late delays the death updates four
ticks. Peer rotates opponent death flags across the pose-live opponents.
Both probes apply Renew without refitting. Pivot updates all angle and
combat history features to the surviving roster, adding kill recency,
trigger continuation and alignment terms. No new pose is inferred. No
evidence about player perception, intent, or causal benefit.

The common retry gate uses refreshed aim, recent activity, previous weapon
family and shot spacing. Direct predicts immediate damage in one fit with Pivot and gate features.
Impossible outcomes for a dead shooter or no opponent left are zeroed for
Pivot and Direct. Round models are scored on the open cohort. Stale uses
pose resources and Resources removes deaths. Neither rolls nonfatal HP
changes forward. Round pricing integrates the retry and immediate-hit
states with training-only conditional prices. Direct predicts victory
from current resources and cues. Oracle observes the future flags only
as a diagnostic.

Post includes an opposing kill by the shooter in 16 prior ticks. Wound
requires opposing firearm damage given in those ticks and no such kill.
Quiet has neither. Aligned means updated angle below 5 log(2) degrees.
First uses the earliest qualifying reading per round in each cohort.
Strict omits both teams, event and map. Teams allows map. Maps excludes
map alone. Brier gains favor the second method. Whole-series intervals
use 10,000 resamples conditional on forecasts, unadjusted. Calibration
and alarms give forecast and observed rates. First alarm crossing per
round, breaking ties by largest probability, median lead on true calls
in seconds at 64 Hz. Overlapping episodes and retrospective examples.
"""

import kosmochlorcue16 as k
import numpy as np
import pandas as pd
from history16 import development
from kosmochlorcue16 import g, m


def readings():
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, i, j, gun, kind, hp = f["events"].T
    key = m.identity(r, i, t)
    fire = (i >= 0) & (kind == 2) & (gun == 1)
    harm = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1) & (kind == 0) & (hp > 0)
    source = np.unique(key[fire])
    landed = np.isin(source, key[harm])
    delay = np.r_[np.diff(source), 999]
    previous = np.r_[999, np.diff(source)].clip(1, 999)
    r = source // 10**8
    t = source % 10**7
    actor = source // 10**7 % 10
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        anchor = f["r"] * 10**7 + f["tick"]
        stamp = r * 10**7 + t
        a = np.searchsorted(anchor, stamp, side="right") - 1
        delta = stamp - anchor[a]
        off = f["off"]
        b = np.searchsorted(off, delta, side="right") - 1
        age = delta - off[b]
        idx = np.flatnonzero((~landed) & (a >= 0) & (delta <= 320) & (age <= 8))
        assert (age[idx] >= 0).all()
        x = f["x"][a[idx], b[idx]]
    u = actor[idx]
    alive = (x[:, :, 5] > 0) & (np.arange(10)[None, :] // 5 != u[:, None] // 5)
    use = alive.any(1) & (x[np.arange(len(idx)), u, 5] > 0)
    idx = idx[use]
    lag = np.where(delay[idx] <= 15, delay[idx], 999)
    event = (lag < 999) & np.r_[landed[1:], False][idx]
    return r[idx], t[idx], actor[idx], x[use], age[idx], previous[idx], alive[use], lag, event


def sample(d):
    r, t, u, x, age, gap, alive, delay, y = readings()
    retry = delay < 999
    j = np.arange(len(u))
    base = k.events()
    old = k.history(base, r, t, u, x, age, alive, m.featurize(x, u, age, gap, alive))
    key = base["dead"]
    probe = (r[:, None] * 100 + np.arange(10)[None, :]) * 10**7 + t[:, None]
    ii = np.searchsorted(key, probe, side="right") - 1
    lag = probe - key[np.maximum(ii, 0)]
    gone = (ii >= 0) & (lag <= age[:, None]) & (x[:, :, 5] > 0)
    updated = alive & ~gone
    closest = old["rival"]
    dead = gone[j, closest]
    assert np.array_equal(dead, ~old["alive"])
    stop = gone[j, u]
    print(
        "all",
        len(r),
        "retry",
        retry.sum(),
        "hits",
        y.sum(),
        "stale",
        dead.sum(),
        "stale retries",
        (dead & retry).sum(),
        "dead shooters",
        stop.sum(),
        (stop & retry).sum(),
        "no enemy",
        (updated.sum(1) == 0).sum(),
        "positive",
        np.sum(y & (updated.sum(1) == 0)),
        flush=True,
    )
    assert not (stop & retry).any() and not (y & ~updated.any(1)).any()
    original = m.extra()
    for values, expected in zip((r, t, u, delay, y), (*original[:3], *original[-2:]), strict=True):
        np.testing.assert_array_equal(values[retry], expected)
    print("prior kill, nonlethal damage, neither")
    kill = old["ages"][:, 2] <= 16
    prior = old["ages"][:, 0] <= 16
    for ix in [kill, ~kill & prior, ~kill & ~prior]:
        print(ix.sum(), np.sum(ix & retry), np.sum(ix & y))
    frame = d.iloc[r].reset_index(drop=True)
    win = d.win.to_numpy()[r] == (u < 5)
    return old, base, r, t, u, x, age, gap, alive, delay, y, frame, win, gone, updated, dead, stop


def rolled(base, r, t, u, x, age, gap, alive, gone):
    # Contacts are rescored against the updated roster. With all opponents
    # gone use a placeholder for indexing and force zero at scoring.
    current = alive & ~gone
    eligible = current.any(1)
    mask = np.where(eligible[:, None], current, alive)
    angles = m.featurize(x, u, age, gap, current)
    updated = k.history(base, r, t, u, x, age, mask, angles)
    return updated


def build(d):
    old, base, r, t, u, x, age, gap, alive, delay, y, frame, win, gone, updated, dead, stop = sample(d)
    j = np.arange(len(r))
    new = rolled(base, r, t, u, x, age, gap, alive, gone)
    latest = x.copy()
    latest[:, :, 5] = np.where(gone, 0, x[:, :, 5])
    pair = k.design(old, list(range(8)))
    fresh = k.design(new, list(range(8)))

    # Add knowledge that the old angular favorite was eliminated.
    def info(mask):
        return np.column_stack([mask, age * mask / 8, mask * gap.clip(0, 16) / 16])

    death = np.c_[pair, info(dead)]
    renew = np.c_[death, new["simple"][:, :9]]
    # Delay the death feed by four ticks, keeping poses and earlier reports.
    key = base["dead"]
    probe = (r[:, None] * 100 + np.arange(10)[None, :]) * 10**7 + t[:, None]
    ii = np.searchsorted(key, probe, side="right") - 1
    lag = probe - key[np.maximum(ii, 0)]
    delayed = gone & (lag >= 4)
    lately = m.featurize(x, u, age, gap, alive & ~delayed)
    stale = np.c_[pair, info(delayed[j, old["rival"]]), lately[:, :9]]
    # Apply the same dead count to different slots within the opposing
    # pose-live roster by cycling the mask. A singleton stays unchanged.
    order = np.argsort(~alive, axis=1, kind="stable")
    n = alive.sum(1)
    ranks = np.arange(10)[None, :]
    before = order[j[:, None], (ranks - 1) % n[:, None]]
    wrong = np.zeros_like(alive)
    wrong[j[:, None], order] = gone[j[:, None], before] & (ranks < n[:, None])
    assert np.array_equal(wrong.sum(1), (gone & alive).sum(1))
    peer = np.c_[pair, info(wrong[j, old["rival"]]), m.featurize(x, u, age, gap, alive & ~wrong)[:, :9]]
    age_k = new["ages"][:, 2]
    kill = age_k <= 16
    # Is the shooter staying on the trigger after a kill, or already
    # aligned with a remaining rival? Last gap is measured through miss.
    face = new["simple"][:, 0]
    active = gap <= 10
    phase = np.c_[
        dead,
        age_k <= 8,
        kill,
        kill & (gap == age_k),
        kill & (gap < age_k),
        kill * face,
        kill * new["simple"][:, 3],
        active * kill,
        kill * face * active,
    ]
    pivot = np.c_[fresh, phase]
    # Wrong-shooter clock: swap just the previous kill time with the
    # nearest living teammate's, keeping the shooter's own damage history.
    team = (
        (np.arange(10)[None, :] // 5 == u[:, None] // 5)
        & (latest[:, :, 5] > 0)
        & (np.arange(10)[None, :] != u[:, None])
    )
    distance = np.linalg.norm(x[:, :, :3] - x[j, u, None, :3], axis=2)
    nearest = np.where(team.any(1), np.where(team, distance, np.inf).argmin(1), u)
    tick = probe[j, nearest]
    index = np.searchsorted(base["kill"], tick) - 1
    other_age = np.where(index >= 0, tick - base["kill"][index], 999).clip(1, 999)
    dec = np.exp(-other_age / 16)
    swapped = pair.copy()
    swapped[:, 25:28] = np.c_[dec, other_age <= 10, dec * old["simple"][:, 0]]
    assert pair.shape[1] == 43
    other = k.design(old, [0, 1, 3, 4, 5, 6, 7])
    # A single retry gate for all conditional-conversion fits.
    family, _, _ = g.equipment(dict(r=r, now=t, actor=u))
    spacing = np.c_[family, gap <= 5, gap == 6, gap == 7]
    gate = np.c_[new["simple"], new["current"][:, :, 0], phase, spacing]
    direct = np.c_[pivot, spacing]
    designs = dict(pair=pair, death=death, renew=renew, pivot=pivot, nokill=other)
    probes = dict(late=stale, peer=peer, swapped=swapped)
    core = k.resources(u, x)
    resources = k.resources(u, latest)
    retry = delay < 999
    print(
        "chosen stale",
        np.sum(dead),
        "after delay",
        np.sum(delayed[j, old["rival"]]),
        "wrong",
        np.sum(wrong[j, old["rival"]]),
        "reacquired",
        np.sum(dead & (face > 0.5)),
        flush=True,
    )
    return dict(
        r=r,
        t=t,
        actor=u,
        delay=delay,
        retry=retry,
        y=y,
        frame=frame,
        win=win,
        kill=kill,
        ages=old["ages"],
        dead=dead,
        lost=stop | ~updated.any(1),
        stop=stop,
        prior=old["rival"],
        rival=new["rival"],
        face=face,
        arms=designs,
        probes=probes,
        gate=gate,
        direct=direct,
        core=core,
        resources=resources,
        raw=np.c_[resources, direct],
    )


def round_price(b, tr, te, retry, pred):
    win = b["win"]
    fit = m.learn(b["resources"], win, tr)
    out = {"resources": fit(b["resources"][te])}
    old = m.learn(b["core"], win, tr)
    out["stale"] = old(b["core"][te])
    direct = m.learn(b["raw"], win, tr)
    out["direct"] = direct(b["raw"][te])
    x, std = m.transform(b["resources"], tr)
    flags = np.c_[b["retry"], b["y"]] * 4.0
    weights = m.logistic(np.c_[x, flags[tr]], win[tr], penalty=125)
    z = std(b["resources"][te]) @ weights[:-2]
    prices = m.expit(z[:, None] + 4 * np.array([0.0, weights[-2], weights[-2:].sum()]))
    for name in ("pair", "renew", "pivot"):
        hit = retry * pred[name][te]
        out[name] = (np.c_[1 - retry, retry - hit, hit] * prices).sum(1)
    out["oracle"] = m.expit(z + flags[te] @ weights[-2:])
    return out


def fit(b, cv, wide):
    y = b["y"]
    retry = b["retry"]
    predictions = {}
    prices = {}

    def assign(bank, key, idx, v):
        bank.setdefault(key, np.full(len(y), np.nan))[idx] = v

    for tr, te in zip(*cv, strict=True):
        for key, raw in b["arms"].items():
            if key in ("death", "nokill") and not wide:
                continue
            apply = m.learn(raw, y, tr & retry)
            assign(predictions, key, te, apply(raw[te]))
            if wide and key in ("renew", "pair"):
                for probe in ("late", "peer") if key == "renew" else ("swapped",):
                    assign(predictions, probe, te, apply(b["probes"][probe][te]))
        predictions["pivot"][te & b["lost"]] = 0.0
        gate = m.learn(b["gate"], retry, tr)(b["gate"][te])
        gate *= ~b["stop"][te]
        assign(predictions, "retry", te, gate)
        if wide:
            v = m.learn(b["direct"], y, tr)(b["direct"][te])
            assign(predictions, "direct", te, v)
        for tag, v in round_price(b, tr, te, gate, predictions).items():
            assign(prices, tag, te, v)
    for v in [*predictions.values(), *prices.values()]:
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
    for key in ("pivot", "direct"):
        if key in predictions:
            predictions[key][b["lost"]] = 0.0
    return predictions, prices


def first(b, base):
    seq = base[np.lexsort((b["actor"][base], b["t"][base], b["r"][base]))]
    return seq[np.unique(b["r"][seq], return_index=True)[1]]


def alarms(rows, b, p):
    for key in ("pair", "renew", "pivot", "direct"):
        v = p[key]
        sel = first_crossing(b, v, 0.20)
        if not len(sel):
            continue
        ok = b["y"][sel]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="round",
                design=key,
                endpoint="immediate",
                n=len(sel),
                one=v[sel].mean(),
                two=ok.mean(),
                threshold=0.20,
                hits=ok.sum(),
                rounds=len(np.unique(b["r"])),
                median_s=np.median(b["delay"][sel[ok]]) / 64 if ok.any() else np.nan,
            )
        )
    old = first_crossing(b, p["pair"], 0.20)
    dropped = old[(p["pivot"][old] < 0.20) & b["dead"][old]]
    print("old alerts stale below threshold", len(dropped), "true", b["y"][dropped].sum(), flush=True)
    for label, mask in (
        ("stale false", b["dead"] & ~b["y"]),
        ("stale recovery", b["dead"] & b["y"]),
        ("post-kill success", b["kill"] & b["y"]),
        ("post-kill failure", b["kill"] & ~b["y"]),
    ):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        metric = p["pair"] - p["pivot"] if label == "stale false" else p["pivot"]
        j = idx[np.argmax(metric[idx])]
        row = b["frame"].iloc[j]
        print(
            "example",
            label,
            row.series,
            row.demo,
            row["round"],
            b["t"][j],
            g.slot(b["actor"][j]),
            "angle",
            g.slot(b["prior"][j]),
            "updated",
            g.slot(b["rival"][j]) if not b["lost"][j] else "none",
            "kill age",
            b["ages"][j, 2],
            "prob",
            np.round([p["pair"][j], p["pivot"][j]], 5),
            "delay",
            b["delay"][j],
            "win",
            b["win"][j],
            flush=True,
        )


def first_crossing(b, v, cut):
    sel = np.flatnonzero(v >= cut)
    seq = sel[np.lexsort((-v[sel], b["t"][sel], b["r"][sel]))]
    return seq[np.unique(b["r"][seq], return_index=True)[1]]


def report(rows, b, split, pred, prices):
    rates = {key: v * pred["retry"] for key, v in pred.items() if key not in ("retry", "direct")}
    if "direct" in pred:
        rates["direct"] = pred["direct"]
    all0 = np.arange(len(b["r"]))
    conditional = np.flatnonzero(b["retry"])
    post = b["kill"]
    old = b["dead"]
    hurt = b["ages"][:, 0] <= 16
    masks = dict(
        stale=old,
        alive=~old,
        post=post,
        live_post=post & ~old,
        wound=hurt & ~post,
        quiet=~hurt & ~post,
        post_aligned=post & ~old & (b["face"] > 0.5),
        post_other=post & ~old & (b["face"] <= 0.5),
    )
    for panel, p, y, base in (
        ("conditional", pred, b["y"], conditional),
        ("open", rates, b["y"], all0),
        ("win", prices, b["win"], all0),
    ):
        scopes = dict(all=base, first=first(b, base))
        if split == "strict":
            scopes.update({tag: base[mask[base]] for tag, mask in masks.items()})
        for scope, idx in scopes.items():
            if not len(idx):
                continue
            if panel == "win":
                arms = [("stale", "resources"), ("resources", "pivot"), ("direct", "pivot"), ("pair", "pivot")]
                if scope == "all":
                    arms += [("oracle", "pivot")]
            else:
                arms = [("pair", "renew"), ("pair", "pivot"), ("renew", "pivot"), ("nokill", "pair")]
                if scope in ("all", "first", "stale", "post"):
                    arms += [
                        ("pair", "death"),
                        ("death", "renew"),
                        ("late", "renew"),
                        ("peer", "renew"),
                        ("swapped", "pair"),
                    ]
                if panel == "open":
                    arms += [("direct", "pivot")]
            for one, two in arms:
                k.summarize(rows, b, panel, split, scope, idx, one, two, y, p)
            if split == "strict" and panel != "win":
                rows.append(
                    dict(
                        panel=panel + "_cal",
                        split=split,
                        scope=scope,
                        design="pivot",
                        endpoint="immediate",
                        n=len(idx),
                        one=p["pivot"][idx].mean(),
                        two=y[idx].mean(),
                        hits=y[idx].sum(),
                        before=p["pair"][idx].mean(),
                        renew=p["renew"][idx].mean(),
                        retry=b["retry"][idx].mean(),
                        win=b["win"][idx].mean(),
                        win_model=prices["pivot"][idx].mean(),
                    )
                )
    if split == "strict":
        alarms(rows, b, rates)


def main():
    d = development()[0]
    b = build(d)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        pred, prices = fit(b, cv, split == "strict")
        report(rows, b, split, pred, prices)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "esseneitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
