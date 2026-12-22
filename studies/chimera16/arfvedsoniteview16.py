"""Arfvedsonite. Which late friendly updates anticipate a new screen?

Offline development study. Use Riebeckite's Open landmark. A quiet
responder lacks estimated enemy sight at impact and 16 ticks before it.
A nearby friendly shooter then dies within 32 ticks to the only rival
on that shooter's estimated screen at impact. Use one reading per ally
death and responder. Set zero at the first four-tick sample on or after
that death. At +48 require both responder and killer alive, no measured
same-rival sight by the responder yet and round open. This spectator
selection uses a future filter for the older models. All update tests
refit on exactly this same sample and outcomes. None measures an
earlier live policy or can trigger advice. Forecast inputs contain no
rival locations or identities. No claims about actual perception,
communication, aim target or causal effects.

Line is the first measured same-rival screen in (+48,+80]. Fast is
by +64, Slow after. Screen includes walls, smoke, flash, scope and
camera checks. Closure is either death or round end before the horizon
without a screen, with endpoint ties counted. Fire is any post-reading
gunshot through +80. Reply requires that first shot strictly after
Line. Safe adds survival. Trade requires killing the rival by 96 ticks
after ally death or earlier round end. Follow additionally requires
Line strictly before Trade. Same-rival gun damage, survival and win
follow Hausmannite. Counts are by responder. Repeated rows can share
the same outcome.

Primary compares Current at +48 against Frozen at +16 for Line. Both
are Ferberite Multi, combining public counts and friendly state,
responder motion, projected paths to shared points on the fallen
ally's last sampled gaze and estimated anonymous gunfire sectors.
Check updates at +24 and +32 through +48 at four-tick spacing. Status updates only public
and personal context including counts, firing, HP, equipment and
flash, holding spacing, motion, geometry and sound at +16. Silent
drops the gun estimates. Old_audio refreshes everything except gun.
Pulse adds gun occupancy counts without directions. Static drops
velocity-projected geometry. Back reverses projected movement.
Step uses footsteps alone over Silent, Both includes both channels.
Recent and Earlier restrict gun reports to the latest and preceding
16 ticks respectively. Mirror rotates bearings by 180 degrees.
Wrong uses the nearest other living ally's reports at the responder
when possible. Drift tracks alignment changes by time bin. Reversed
inverts the bin order only for Drift's extra features. Team adds
nearby teammates' angular support for points on the friendly gaze.

Sound follows Scorodite's four eight-tick bins through each reading.
Limit steps and gunfire to 1100 and 2000 units respectively. Suppress
a bin with another friendly source present and quantize the remaining
resultant to 30 degrees relative to facing. Interpolation uses samples
no later than the reading. One channel need not be one emitter.

An exploratory check after strong +40 results includes +36 and +44,
Twin averaging predictions at +40 and +48, and Landmark rows. Each
Landmark refits at that reading using only eligibility through that
reading and targets in the immediately following half second. Trade
keeps the same absolute deadline. Its +16 comparison uses the same
survivors as that particular clock. These are overlapping windows.
Require both living poses at the readings and all 12-tick responder
velocity lags. One +24 responder pose is unavailable in the main
sample. Keep that row in the earlier eligible panel only.

Strict refits exclude both teams, event and map. Teams permits map.
Maps excludes map alone. Fit Tantalite ridge logistic models with
training-only scales. Positive gain means lower Brier than reference.
Intervals resample whole series 5000 times holding predictions fixed.
Require exact responder poses for each reading and its 12-tick velocity lag.
First uses earliest eligible death per round. Quiet requires no prior
responder gunshot from impact through +48 and no HP loss since impact.
Calls keep the first crossing per round then highest score. Lead is
median seconds to measured event among hits. Examples give impact
tick, relative ticks at 64 Hz and one-based team slots. All secondary
comparisons exploratory.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from ferberiteview16 import (
    OUT,
    bootstrap,
    design,
    events,
    eye,
    features,
    first,
    folds,
    geometry,
    history,
    load,
    logits,
    norm,
    pose,
    ray,
    read,
    scale,
    subset,
)
from orpimentview16 import signals
from ramsdelliteview16 import affinity, angle
from scipy.special import expit

FILE = OUT / "arfvedsoniteview.csv"
AGES = (16, 24, 32, 36, 40, 44, 48)
KEYS = ("line", "fast", "slow", "closed", "fire", "reply", "safe", "hit", "trade", "follow", "survive", "win")


def prepare():
    ds = load()
    d = ds[0]
    z = read()
    base = design(ds, z)
    initial = history(base, z)
    keep = np.ones(len(base["r"]), bool)
    picks = []
    for age in AGES:
        at = base["clock"] + age
        keep &= (base["loss"] > at) & (base["foe_loss"] > at) & (base["remaining"] > at) & (base["line"] > at)
        for lag in (0, 12):
            seen = pose(initial, base, at - lag, base["i"])[:, 5] > 0
            if not seen[keep].all():
                print("missing responder", age, lag, int((~seen & keep).sum()), flush=True)
            keep &= seen
        keep &= pose(initial, base, at, base["opponent"])[:, 5] > 0
        picks.append(np.flatnonzero(keep))
    del initial
    sizes = [len(a) for a in picks]
    print("cohorts", sizes, flush=True)
    q = subset(base, np.concatenate(picks))
    q["when"] = q["clock"] + np.repeat(AGES, sizes)
    bank = history(q, z)
    y = events(ds, q)
    forms = features(ds, q, z, bank)
    projected = geometry(d, q, y, forms, bank, z)
    # Freshly eligible at each clock. Compare its own next half-second with a stale release.
    panels = {}
    offset = 0
    final = []
    for age, pick in zip(AGES, picks, strict=True):
        old = np.searchsorted(picks[0], pick)
        np.testing.assert_array_equal(picks[0][old], pick)
        block = slice(offset, offset + len(pick))
        shot = q["answer"][block] <= q["when"][block] + 32
        targets = dict(
            line=y["early"][block],
            fire=shot,
            reply=y["ordered"][block] & shot,
            trade=y["trade"][block],
            win=y["win"][block],
        )
        live = projected["multi"][block]
        quiet = np.c_[forms["full"][block], projected["follow"][block, -12:]]
        forecast = dict(
            current=live,
            frozen=projected["multi"][old],
            silent=quiet,
            both=np.c_[live, forms["step"][block, -5:]],
            static=projected["static"][block],
        )
        panels[age] = (q["r"][block], targets, forecast)
        lookup = np.searchsorted(pick, picks[-1])
        np.testing.assert_array_equal(pick[lookup], picks[-1])
        final.append(offset + lookup)
        offset += len(pick)
    ix = np.concatenate(final)
    n = len(picks[-1])
    q, y, forms, projected = [subset(a, ix) for a in (q, y, forms, projected)]
    bank["x"] = bank["x"][final[-1]]
    end = slice(-n, None)
    t = subset(q, end)
    y = subset(y, end)
    at = t["when"]
    line = t["line"] <= at + 32
    fast = t["line"] <= at + 16
    closed = ~line & (np.minimum.reduce([t["remaining"], t["loss"], t["foe_loss"]]) <= at + 32)
    fire = t["answer"] <= at + 32
    reply = line & fire & (t["answer"] > t["line"])
    y.update(
        line=line,
        fast=fast,
        slow=line & ~fast,
        fire=fire,
        closed=closed,
        reply=reply,
        safe=reply & y["survive"],
        follow=y["trade"] & line & (t["foe_loss"] > t["line"]),
    )
    assert (line == y["early"]).all()
    assert ((at + 32) <= 128).all()
    raw = ds[3]
    actors = dict(bank, r=t["r"], tick=t["tick"], j=t["i"])
    audio = reports(actors, raw, t)
    total = projected["multi"]
    current = total[end]
    stale = total[:n]
    status = stale.copy()
    status[:, :25] = current[:, :25]
    gun = forms["gun"][end, -5:]
    step = forms["step"][end, -5:]
    np.testing.assert_allclose(audio["gun"], gun, atol=1e-6)
    np.testing.assert_allclose(audio["step"], step, atol=1e-6)
    silent = np.c_[forms["full"][end], projected["follow"][end, -12:]]
    old_silent = np.c_[forms["full"][:n], projected["follow"][:n, -12:]]
    t.update(
        quiet=~t["volley"] & (current[:, 19] == 0),
        wounded=current[:, 19] > 0,
        start_step=q["step"][:n],
        start_gun=q["gun"][:n],
        new_shot=t["volley"] & ~q["volley"][:n],
        moved=t["speed"] >= 12,
    )
    matrices = dict(
        frozen=stale,
        current=current,
        status=status,
        silent=silent,
        old_silent=old_silent,
        old_audio=np.c_[silent, forms["gun"][:n, -5:]],
        audio_only=np.c_[old_silent, gun],
        static=projected["static"][end],
        back=projected["back"][end],
        forward=projected["follow"][end],
        pulse=np.c_[silent, gun[:, :2]],
        step=np.c_[silent, step],
        both=np.c_[current, step],
        drift=np.c_[current, audio["track"]],
        reversed=np.c_[current, audio["reverse"]],
        team=np.c_[current, step, audio["peer"]],
    )
    for k in ("mirror", "wrong", "recent", "earlier"):
        matrices[k] = np.c_[silent, audio[k]]
    for j in range(1, len(AGES) - 1):
        matrices["age" + str(AGES[j])] = total[j * n : (j + 1) * n]
    print("labels", {k: int(y[k].sum()) for k in KEYS}, flush=True)
    return d, t, y, matrices, panels


def reports(bank, raw, t):
    at = t["when"]
    r = np.arange(len(at))
    who = t["i"]
    now = pose(bank, t, at, who)
    before = pose(bank, t, at - 12, who)
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    team = bank["x"][r, bank["off"].searchsorted(at)].astype(float)
    slot = t["side"][:, None] * 5 + np.arange(5)
    peers = team[r[:, None], slot]
    good = peers[:, :, 5] > 0
    on = np.zeros((len(r), 5, 8), bool)
    az = np.zeros_like(on, float)
    sound = raw[(raw[:, 2] >= 0) & ((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1)))]
    for k in np.unique(at):
        ix = np.flatnonzero(at == k)
        q = dict(ids=ix, valid=good[ix])
        on[ix], az[ix] = signals(bank, sound, q, k, peers[ix, :, 3])
    ix = who % 5
    live = good.copy()
    live[r, ix] = False
    span = norm(peers[:, :, :3] - now[:, None, :3])
    partner = np.where(live.any(1), np.where(live, span, np.inf).argmin(1), ix)
    t["swap"] = partner != ix
    t["peer_count"] = live.sum(1)
    a = on[r, ix]
    z = az[r, ix]
    t["recent_gun"] = a[:, 4:6].any(1)
    t["recent_step"] = a[:, :2].any(1)

    def orient(mask, bearing):
        return np.column_stack(
            [(mask * affinity(bearing - v[:, None])).max(1) for v in (now[:, 3], before[:, 3], ally[:, 3])]
        )

    def summary(mask, bearing):
        return np.c_[mask[:, :2].sum(1), mask[:, 2:].sum(1), orient(mask, bearing)]

    def sliding(mask, bearing):
        fresh = orient(mask[:, :2], bearing[:, :2])
        old = orient(mask[:, 2:], bearing[:, 2:])
        last = bearing[r, mask[:, :2].argmax(1)]
        prev = bearing[r, 2 + mask[:, 2:].argmax(1)]
        same = mask[:, :2].any(1) & mask[:, 2:].any(1)
        overlap = affinity(last - prev - now[:, 3] + before[:, 3]) * same
        return np.c_[
            overlap,
            fresh,
            old,
            fresh[:, 0] - fresh[:, 1],
            old[:, 0] - old[:, 1],
            (fresh[:, 0] - old[:, 0]) * (mask[:, :2].any(1) & mask[:, 2:].any(1)),
        ]

    # At three depths, summarize whether listeners agree in a given bin.
    points = eye(ally)[:, None] + ray(ally)[:, None] * np.array([192, 480, 896])[None, :, None]
    projected = angle(points[:, None] - eye(peers)[:, :, None])
    support = affinity(az[:, :, :, None] - projected[:, :, None]) * on[:, :, :, None]
    mates = (support * live[:, :, None, None]).sum(1)
    joint = support[r, ix] * mates
    cues = []
    for s in (slice(0, 4), slice(4, 8)):
        cues.extend([mates[:, s].max((1, 2)), joint[:, s].max((1, 2)), mates[:, s].mean((1, 2))])
    return dict(
        gun=summary(a[:, 4:], z[:, 4:]),
        step=summary(a[:, :4], z[:, :4]),
        mirror=summary(a[:, 4:], z[:, 4:] + 180),
        wrong=summary(on[r, partner, 4:], az[r, partner, 4:]),
        recent=np.c_[a[:, 4:6].sum(1), orient(a[:, 4:6], z[:, 4:6])],
        earlier=np.c_[a[:, 6:].sum(1), orient(a[:, 6:], z[:, 6:])],
        track=sliding(a[:, 4:], z[:, 4:]),
        reverse=sliding(a[:, 4:][:, ::-1], z[:, 4:][:, ::-1]),
        peer=np.column_stack(cues),
    )


PRIMARY = (
    "age36",
    "age44",
    "current",
    "frozen",
    "silent",
    "old_silent",
    "old_audio",
    "status",
    "step",
    "both",
    "pulse",
    "static",
    "team",
    "age24",
    "age32",
    "age40",
    "recent",
    "earlier",
    "drift",
    "reversed",
    "wrong",
    "mirror",
    "forward",
    "back",
)
TESTS = (
    ("age40", "frozen"),
    ("age40", "age36"),
    ("age44", "age40"),
    ("current", "age44"),
    ("twin", "frozen"),
    ("twin", "current"),
    ("twin", "age40"),
    ("current", "frozen"),
    ("current", "status"),
    ("status", "frozen"),
    ("current", "age40"),
    ("age40", "age32"),
    ("age32", "age24"),
    ("age24", "frozen"),
    ("current", "age32"),
    ("silent", "old_silent"),
    ("current", "silent"),
    ("current", "old_audio"),
    ("old_audio", "frozen"),
    ("audio_only", "frozen"),
    ("current", "pulse"),
    ("step", "silent"),
    ("both", "current"),
    ("both", "step"),
    ("team", "both"),
    ("recent", "earlier"),
    ("current", "wrong"),
    ("current", "mirror"),
    ("drift", "current"),
    ("drift", "reversed"),
    ("current", "static"),
    ("forward", "back"),
)
SECONDARY = ("line", "reply", "trade", "win")


def fit(d, t, y, x):
    group, cv = folds(d, t["r"])
    goal = np.column_stack([y[k] for k in KEYS]).astype(float)
    result = {}
    for split, parts in cv.items():
        forecasts = {}
        for name, matrix in x.items():
            if split != "strict" and name not in PRIMARY:
                continue
            pred = np.full_like(goal, np.nan)
            for a, b in parts:
                tr, te = a[group], b[group]
                assert not (tr & te).any() and np.isnan(pred[te]).all()
                v, w = scale(matrix, tr, te)
                beta = logits(v, goal[tr], steps=22)
                pred[te] = expit(w @ beta)
            assert np.isfinite(pred).all()
            forecasts[name] = pred
        forecasts["twin"] = (forecasts["age40"] + forecasts["current"]) / 2
        print(
            split,
            "line",
            {k: round(float(np.mean((q[:, 0] - goal[:, 0]) ** 2)), 6) for k, q in forecasts.items()},
            flush=True,
        )
        result[split] = forecasts
    return result


def aggregate(d, t, y, res, rows):
    r = t["r"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    masks = dict(
        all=r >= 0,
        first=fst,
        ct=t["side"] == 1,
        t=t["side"] == 0,
        quiet=t["quiet"],
        unfired=~t["volley"],
        volley=t["volley"],
        new_shot=t["new_shot"],
        wounded=t["wounded"],
        moved=t["moved"],
        still=~t["moved"],
        project=t["projects"],
        blocked=t["blocked"],
        gun=t["gun"],
        step=t["step"],
        swap=t["swap"],
        fresh_gun=t["recent_gun"],
        fresh_step=t["recent_step"],
        new_gun=t["gun"] & ~t["start_gun"],
        lost_gun=~t["gun"] & t["start_gun"],
        no_sound=~(t["gun"] | t["step"]),
    )
    for name, m in masks.items():
        info = dict(scope=name, n=m.sum(), rounds=len(np.unique(r[m])))
        rows.append(
            dict(
                kind="counts",
                **info,
                **{k: y[k][m].sum() for k in KEYS},
                **{k: t[k][m].sum() for k in ("volley", "gun", "step", "projects", "moved")},
            )
        )
        if m.sum() < 60:
            continue
        ci = bootstrap(d, r[m])
        for split, models in res.items():
            if split != "strict" and name not in ("all", "first", "quiet"):
                continue
            for model, ref in TESTS:
                if model not in models or ref not in models:
                    continue
                if name not in ("all", "first", "quiet") and (model, ref) not in (
                    ("current", "frozen"),
                    ("current", "silent"),
                    ("current", "age40"),
                    ("current", "status"),
                    ("both", "current"),
                    ("current", "static"),
                ):
                    continue
                keep = ("line",)
                if name in ("all", "first", "quiet"):
                    keep = SECONDARY
                    if name == "all" and model in (
                        "current",
                        "silent",
                        "both",
                        "old_audio",
                        "status",
                        "age40",
                        "age32",
                        "age24",
                    ):
                        keep = KEYS
                    if (model, ref) == ("current", "frozen"):
                        keep = KEYS
                for k in keep:
                    i = KEYS.index(k)
                    p = models[model][m, i]
                    q = models[ref][m, i]
                    a = (p - y[k][m]) ** 2
                    b = (q - y[k][m]) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            **info,
                            split=split,
                            target=k,
                            model=model,
                            ref=ref,
                            score=a.mean(),
                            base=b.mean(),
                            hits=y[k][m].sum(),
                            pred=p.mean(),
                            observed=y[k][m].mean(),
                            delta=np.abs(p - q).mean(),
                            **ci(b - a),
                        )
                    )


def alerts(d, t, y, p, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for k, cuts in (
        ("line", (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)),
        ("reply", (0.05, 0.10, 0.15)),
        ("trade", (0.05, 0.1, 0.15)),
    ):
        j = KEYS.index(k)
        for scope, m in dict(all=r >= 0, quiet=t["quiet"]).items():
            for name in ("frozen", "current", "both"):
                q = p[name][:, j]
                meta = dict(target=k, scope=scope, model=name, rounds=len(np.unique(r[m])))
                for lo, hi in pairwise((0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.01)):
                    ids = m & (q >= lo) & (q < hi)
                    if ids.any():
                        rows.append(
                            dict(
                                kind="bin",
                                **meta,
                                cut=lo,
                                n=ids.sum(),
                                hits=y[k][ids].sum(),
                                pred=q[ids].mean(),
                                observed=y[k][ids].mean(),
                            )
                        )
                for cut in cuts:
                    idx = first(r, clock, q, m & (q >= cut))
                    if not len(idx):
                        continue
                    hits = idx[y[k][idx]]
                    field = {"line": "line", "reply": "answer", "trade": "foe_loss"}[k]
                    lead = (t[field][hits] - t["when"][hits]) / 64
                    rows.append(
                        dict(
                            kind="call",
                            **meta,
                            cut=cut,
                            n=len(idx),
                            hits=len(hits),
                            miss=len(idx) - len(hits),
                            pred=q[idx].mean(),
                            observed=y[k][idx].mean(),
                            lead=np.median(lead) if len(hits) else np.nan,
                            soon=(lead <= 0.125).sum(),
                            **{key: y[key][idx].sum() for key in KEYS},
                        )
                    )
                    if (scope, k, name, cut) != ("all", "line", "current", 0.15):
                        continue
                    for label, valid in dict(
                        trade=y["follow"],
                        quiet=t["quiet"] & y["reply"],
                        step=t["step"] & y["line"],
                        early=y["fast"] & t["gun"] & y["reply"],
                        miss=~(y["line"] | y["closed"]),
                        closed=y["closed"],
                    ).items():
                        candidates = idx[valid[idx]]
                        if not len(candidates):
                            continue
                        a = candidates[np.argmax(q[candidates] - p["frozen"][candidates, j])]
                        ex = d.iloc[r[a]]
                        print(
                            "example",
                            label,
                            ex.pair,
                            ex["map"],
                            ex["round"],
                            int(t["tick"][a]),
                            "CT" if t["side"][a] else "T",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            {
                                s: round(float(p[s][a, j]), 4)
                                for s in ("frozen", "age32", "age40", "silent", "current", "both")
                            },
                            {
                                s: int(t[s][a])
                                for s in (
                                    "death",
                                    "when",
                                    "step",
                                    "gun",
                                    "quiet",
                                    "projects",
                                    "line",
                                    "answer",
                                    "foe_loss",
                                    "loss",
                                )
                            },
                            {s: int(y[s][a]) for s in ("reply", "trade", "survive", "win")},
                            flush=True,
                        )
    for ref in ("frozen", "age32", "age40", "silent"):
        gap = p["current"][:, 0] - p[ref][:, 0]
        for lo, hi in pairwise((-1, -0.15, -0.05, -0.01, 0.01, 0.05, 0.15, 1)):
            m = (gap >= lo) & (gap < hi)
            if m.any():
                rows.append(
                    dict(
                        kind="change",
                        ref=ref,
                        cut=lo,
                        n=m.sum(),
                        pred=p["current"][m, 0].mean(),
                        base=p[ref][m, 0].mean(),
                        observed=y["line"][m].mean(),
                        **{key: y[key][m].sum() for key in KEYS},
                    )
                )


def live_reviews(d, panels, rows):
    for age, (r, targets, forms) in panels.items():
        group, cv = folds(d, r)
        truth = np.column_stack(list(targets.values())).astype(float)
        ci = bootstrap(d, r)
        for split, parts in cv.items():
            if split != "strict" and age not in (40, 48):
                continue
            forecast = {}
            for key, z in forms.items():
                pred = np.full_like(truth, np.nan)
                for a, b in parts:
                    tr, te = a[group], b[group]
                    v, w = scale(z, tr, te)
                    pred[te] = expit(w @ logits(v, truth[tr], steps=22))
                assert np.isfinite(pred).all()
                forecast[key] = pred
            for method, ref in (
                ("current", "frozen"),
                ("current", "silent"),
                ("both", "current"),
                ("current", "static"),
            ):
                for j, k in enumerate(targets):
                    p = forecast[method][:, j]
                    a = (p - truth[:, j]) ** 2
                    b = (forecast[ref][:, j] - truth[:, j]) ** 2
                    rows.append(
                        dict(
                            kind="landmark",
                            scope="age" + str(age),
                            split=split,
                            n=len(r),
                            rounds=len(np.unique(r)),
                            target=k,
                            model=method,
                            ref=ref,
                            pred=p.mean(),
                            observed=truth[:, j].mean(),
                            hits=truth[:, j].sum(),
                            score=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def main():
    d, t, y, x, panels = prepare()
    p = fit(d, t, y, x)
    rows = []
    aggregate(d, t, y, p, rows)
    alerts(d, t, y, p["strict"], rows)
    live_reviews(d, panels, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "target", "model", "ref", "split", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and scope=='all' and split=='strict' and target=='line'")[
            ["model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
