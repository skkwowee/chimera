"""Heather. Does a nearby teammate trade the fight or fall to the same gun?

Development only. At 32 ticks after a Camellia death, while the round
continues, let A and E be the closest opposing survivors. B is A's nearest
living teammate. Use either side independently whenever a teammate lives.
Same selection as Gentian, now including B already active. Deduplicate
simultaneous origins by round, time and A. No later event or round duration
is needed to issue the forecast. Overlap within matches remains.

Primary: strict held summed Brier over the six states formed by E killing A
yes/no crossed with B killing E, E killing B or neither, from 1 through
96 ticks after the pause. Use opposing firearm deaths only. Death to a
different player or hazard never credits E. Double includes either victim
first. Trade in the score means both E kills A and B kills E. The timing
audit separately counts exact ties, actual order and whether B dealt gun
damage to E while A still lived, including the preceding 32 ticks.

The two marginal forecasts use Gentian Lane, recent gun and injury clocks,
and B's current weapon, posture and exposures. Fit E killing A, B-E
resolution and B killing E given resolution on each training fold. Product
multiplies the two marginal laws. Joint fits E killing A on training
outcomes with the two non-null resolutions interacting with current player
spacing, sight and recent firing/first injury timing. At inference evaluate
all hypothetical resolutions without any actual future events, then shift
all three conditional logits by a common offset to restore the original
E-kills-A probability exactly. This holds both marginal forecasts fixed.

Constant fits just two odds ratios. Sight drops action interactions.
Peer substitutes second nearest living teammate C for B only in interaction
features where available. Past shifts the extra 32 ticks to end at the
original kill. Inverse reverses the fitted dependence. Free leaves the
conditional logits unshifted. Unchanged marginal controls and joint terms
use training-only scaling and clipping at six standard deviations and ridge
penalties 80 and 160 respectively. Conditionals used as training supervision
never select the held opportunities. All comparisons except Joint versus
Product on six-state strict Brier are exploratory.

Other scopes distinguish B shooting after the origin, A-E injury, B already
damaging E and dual volleys. Trade and Double are individual cells. Both
asks for either of them. Intervals resample whole series at fixed forecasts
and gains are reductions in Brier. Strict excludes event, teams and map.
Maps, teams and extra are overlapping development refits. Alerts are first
crossings per round with ties by highest forecast and then lowest slot.
Volume matches retrospective alert budgets via round maxima. Lead is median
seconds from pause until the second death on true alerts.

Update rows are a separate, exploratory forecast issued only when E
actually kills A before the horizon, with B and E alive and the round
still running. Keep the original deadline, including short remaining times.
Clock uses the original observations and elapsed time. State adds gun
damage to B and E from all enemies, A and E fire counts since the pause,
and time since first new E injury to A. Pace adds B firing records and
E hitting B in the 32 ticks through the loss. Fresh includes B damaging E
in this window. Previous takes the same B terms over 32 ticks ending at
the earlier pause, Alternate takes them from C instead of B when present.
At the updated clock Trade means B kills E, Repeat means E kills B, and
Hit means B inflicts new gun damage on E, strictly after the known loss.
Earlier means B damaged E during the prior 32 ticks. Unique collapses
all forecasts updated at the same actual A death to the earliest original
forecast, breaking ties by lower B slot. Live rows are first
threshold crossings after this update. Geometry and
discharges are spectator proxies. A firearm discharge need not target the
closest opponent. Death or sight order cannot establish communication,
causality or an intended trade.
"""

import numpy as np
import pandas as pd
from gentiancue16 import OUT, cohort, factors, frames, stats
from quincecue16 import logistic, normalize
from scipy.special import expit


def collect(z, t):
    """Vectorized event windows. First post-pause outcome tick is 1."""
    h = t["h"]
    n = len(h)
    with np.load(OUT / "popfire-local.npz") as file:
        ev = file["events"]
    l, r = np.searchsorted(ev[:, 0], [z["r"][h], z["r"][h] + 1])
    lens = r - l
    clock = np.repeat(np.arange(n), lens)
    index = np.arange(len(clock)) + np.repeat(l - (np.cumsum(lens) - lens), lens)
    dt = ev[index, 1] - z["tick"][h[clock]]
    good = (dt > -32) & (dt <= 128)
    dt = dt[good]
    clock = clock[good]
    i, j, gun, kind, hp = ev[index[good], 2:].T
    shoot = (kind == 2) & (gun == 1) & (i >= 0)
    duel = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
    hurt = duel & (kind == 0) & (hp > 0)
    death = duel & (kind == 1)
    future = dt > 32
    present = (dt > 0) & ~future
    past = dt <= 0
    a, b, c, e = (t[k][clock] for k in ("a", "b", "c", "e"))

    def first(test):
        lag = np.full(n, 999)
        np.minimum.at(lag, clock[test], dt[test])
        return lag

    def bin_count(mask):
        k = clock[mask] * 8 + (dt[mask] + 31) // 8
        return np.bincount(k, minlength=n * 8).reshape(n, 8)

    shot = []
    step = []
    dmg = []
    for who in (a, b, c, e):
        shot.append(bin_count(~future & shoot & (i == who)))
        step.append(bin_count(~future & (kind == 3) & (i == who)))
        dmg.append(
            np.column_stack(
                [
                    first(present & hurt & flag) < 999
                    for flag in ((i == who), (j == who), (i == who) & (j == e), (j == who) & (i == e))
                ]
            )
        )
    t.update(fire=np.stack(shot, 1), step=np.stack(step, 1), damage=np.stack(dmg, 1))

    def timeline(actor, window, shift):
        lag = np.column_stack(
            [
                first(window & event)
                for event in (
                    shoot & (i == a),
                    shoot & (i == actor),
                    hurt & (i == a) & (j == e),
                    hurt & (i == e) & (j == a),
                    hurt & (i == actor) & (j == e),
                    hurt & (i == e) & (j == actor),
                )
            ]
        )
        return np.where(lag == 999, 999, lag + shift)

    now = timeline(b, present, 0)
    other = timeline(c, present, 0)
    old = timeline(b, past, 32)
    t["quiet"] = first(shoot & (dt >= 0) & ~future & (i == b)) == 999

    def until(event):
        v = first(event)
        return np.where(v < 999, v - 32, 999)

    ak = until(death & future & (i == e) & (j == a))
    bk = until(death & future & (i == e) & (j == b))
    ek = until(death & future & (i == b) & (j == e))
    assert not ((bk < 999) & (ek < 999)).any()
    assert not ((ak < 999) & (ek < ak)).any()
    hit = until(hurt & (dt > 0) & (i == b) & (j == e))
    receive = until(hurt & (dt > 0) & (i == e) & (j == a))
    shot_b = until(shoot & future & (i == b))
    assert not ((ek < 999) & (hit > ek)).any()
    t["clock"] = np.c_[ak, bk, ek, hit, receive, shot_b]
    t["dyad"] = (ek < 999).astype(int) + 2 * (bk < 999)
    t["fall"] = ak < 999
    print("counts", n, t["quiet"].sum(), np.bincount(3 * t["fall"] + t["dyad"]), flush=True)
    return now, old, other


def design(z, x, t, g, pack):
    now, old, peer = pack
    h, a, b, c, e = (t[k] for k in ("h", "a", "b", "c", "e"))
    raw = np.c_[now[:, [0, 2, 3]], peer[:, 1]]
    f, flags = factors(z, x, t, g, raw)

    def recency(when):
        return (33 - when).clip(min=0) / 32

    def observe(i, data, past=False):
        idx = 0 if past else 4
        tick = 3 if past else 7
        ba = g[h, idx, i, a]
        be = g[h, idx, i, e]
        ae = g[h, idx, a, e]
        eb = g[h, idx, e, i]
        ea = g[h, idx, e, a]
        hp = x[h, tick, i, 5]
        s, k, ae_hit, ea_hit, be_hit, eb_hit = data.T
        harm = np.minimum(ae_hit, ea_hit)
        seen = ba[:, 3] > 0
        shared = (be[:, 3] > 0) & (ae[:, 3] > 0)
        line = np.c_[ba[:, 0], seen, shared, be[:, 6], ae[:, 6], eb[:, 6] - ea[:, 6], hp / 100]
        volley = (s < 999) & (k < 999)
        action = np.c_[
            k < 999,
            volley,
            seen & (s < 999),
            recency(harm),
            recency(be_hit),
            recency(eb_hit),
            (harm < k) & (k < 999),
            volley & (np.abs(s - k) <= 8),
        ]
        return np.c_[line, action]

    actual = observe(b, now)
    shifted = observe(b, old, True)
    swap = observe(np.where(t["spare"], c, b), np.where(t["spare"][:, None], peer, now))
    base = np.c_[
        f["lane"],
        t["fire"][:, 1, 4:].sum(1),
        recency(now[:, [1, 4, 5]]),
        t["damage"][:, 1, 2:4],
        actual[:, 7:],
        t["quiet"],
        x[h, 7, a, 8:12],
        x[h, 7, e, 8:12],
        x[h, 7, a, 14],
        x[h, 7, e, 14],
    ]
    assert np.isfinite(base).all()
    flags = dict(
        all=flags["all"],
        spare=t["spare"],
        quiet=t["quiet"],
        active=~t["quiet"],
        partner=flags["shot"],
        stable=flags["stable"],
        shared=flags["stable_shared"],
        hurt=(now[:, 2:4] < 999).any(1),
        injured=now[:, 3] < 999,
        help=now[:, 4] < 999,
        dual=(now[:, 0] < 999) & (now[:, 1] < 999),
        after=actual[:, -2] > 0,
        together=actual[:, -1] > 0,
    )
    return base, dict(joint=actual, constant=actual[:, :0], sight=actual[:, :7], peer=swap, past=shifted), flags


def balanced(p, q, logits):
    # For a 2 x 3 table with fixed rows and columns, matching the first
    # binary margin only needs a one-dimensional monotone solve.
    lo = np.full_like(p, -95)
    hi = np.full_like(p, 95)
    for _ in range(50):
        mid = (lo + hi) / 2
        value = (q * expit(logits + mid[:, None])).sum(1)
        left = value < p
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    pos = q * expit(logits + mid[:, None])
    np.testing.assert_allclose(pos.sum(1), p, atol=1e-10)
    return np.c_[q - pos, pos]


def interaction(x, f, train, held, role, y):
    # Fit on observed directions in training. Append *hypothetical* B/E
    # resolution categories to held rows. Standardization never sees
    # held directions. Reference cell is no resolution.
    u = np.c_[np.ones(len(x)), x]
    obs = np.eye(3)[role[train], 1:]
    train_block = (u[train, None, :] * obs[:, :, None]).reshape(len(train), -1)
    a = np.zeros_like(u[held])
    possible = np.concatenate([np.c_[a, a], np.c_[u[held], a], np.c_[a, u[held]]])
    block = normalize(np.concatenate([train_block, possible]), np.arange(len(train)))[:, 1:]
    matrix = np.c_[f[train], block[: len(train)]]
    beta = logistic(matrix, y[train], penalty=160)
    return (block[len(train) :] @ beta[f.shape[1] :]).reshape(3, len(held)).T + (f[held] @ beta[: f.shape[1]])[:, None]


def forecasts(z, t, base, variants, split):
    h = t["h"]
    train = z["train"][split][:, h]
    held = z["test"][split][:, h]
    assert not (held & train).any() and held.sum(0).max() == 1
    y = t["fall"]
    role = t["dyad"]
    use = list(variants) if split == "strict" else ["joint", "constant"]
    bank = {k: np.zeros((len(y), 6)) for k in ["product", "inverse", "free", *use]}
    for active, score in zip(train, held, strict=True):
        if not score.any():
            continue
        tr = np.flatnonzero(active)
        te = np.flatnonzero(score)
        only = np.flatnonzero(active & (role > 0))
        f = normalize(base, tr)
        v = normalize(base, only)
        p = expit(f[te] @ logistic(f[tr], y[tr], penalty=80))
        either = expit(f[te] @ logistic(f[tr], role[tr] > 0, penalty=80))
        cover = expit(v[te] @ logistic(v[only], role[only] == 1, penalty=80))
        q = np.c_[1 - either, either * cover, either * (1 - cover)]
        bank["product"][te] = np.c_[(1 - p[:, None]) * q, p[:, None] * q]
        for key in use:
            logits = interaction(variants[key], f, tr, te, role, y)
            bank[key][te] = balanced(p, q, logits)
            if key == "joint":
                bank["inverse"][te] = balanced(p, q, -logits)
                bank["free"][te] = np.c_[q * expit(-logits), q * expit(logits)]
    mask = held.any(0)
    for k, v in bank.items():
        assert np.isfinite(v).all() and v.min() >= -1e-12
        np.testing.assert_allclose(v[mask].sum(1), 1, atol=1e-10)
        if k != "free":
            np.testing.assert_allclose(v[:, 3:].sum(1), bank["product"][:, 3:].sum(1), atol=1e-10)
            np.testing.assert_allclose(v[:, 3:] + v[:, :3], bank["product"][:, 3:] + bank["product"][:, :3], atol=1e-10)
    return mask, bank


def summaries(d, t, flags, rows):
    ak, bk, ek, hit, receive, _ = t["clock"].T
    for scope, q in flags.items():
        trade = q & (ak < 999) & (ek < 999)
        double = q & (ak < 999) & (bk < 999)
        risk = q & (ak < 999)
        aided = risk & (hit < ak)
        cover = q & (ek < 999) & (ak == 999)
        rows.append(
            dict(
                task="events",
                scope=scope,
                n=q.sum(),
                hits=risk.sum(),
                trade=trade.sum(),
                double=double.sum(),
                during=aided.sum(),
                before=(trade & (hit < ak)).sum(),
                after=(trade & (hit > ak)).sum(),
                tied=(trade & (hit == ak)).sum(),
                tied_death=(trade & (ak == ek)).sum(),
                repeat=(double & (ak < bk)).sum(),
                reverse=(double & (ak > bk)).sum(),
                same=(double & (ak == bk)).sum(),
                repeat_hit=(double & (hit < ak)).sum(),
                relief=cover.sum(),
                duel=(cover & (receive < ek)).sum(),
                series=d.series[q].nunique(),
            )
        )


def projections(p, task):
    if task == "six":
        return p
    j = {"trade": [4], "double": [5], "both": [4, 5]}[task]
    x = p[:, j].sum(1)
    return np.c_[1 - x, x]


def report(d, split, mask, t, bank, flags, rows):
    truth = np.eye(6)[3 * t["fall"] + t["dyad"]]
    for task in ("six", "both", "trade", "double"):
        target = projections(truth, task)
        proposals = {k: projections(v, task) for k, v in bank.items()}
        loss = {k: ((v - target) ** 2).sum(1) / (1 if task == "six" else 2) for k, v in proposals.items()}
        surprisal = {k: -np.log((v * target).sum(1).clip(min=1e-12)) for k, v in proposals.items()}
        for key, ref in [("joint", k) for k in bank if k != "joint"] + [("constant", "product"), ("free", "product")]:
            for scope, subset in flags.items():
                if scope != "all" and not (
                    split == "strict" and key == "joint" and (ref == "product" or (scope == "spare" and ref == "peer"))
                ):
                    continue
                q = mask & subset
                delta = loss[ref][q] - loss[key][q]
                nll = surprisal[ref][q] - surprisal[key][q]
                p = proposals[key][q]
                b = proposals[ref][q]
                hits = target[q, 1:].sum()
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        split=split,
                        model=key,
                        ref=ref,
                        n=q.sum(),
                        hits=hits,
                        rate=hits / q.sum(),
                        forecast=p[:, 1:].sum(1).mean(),
                        prior=b[:, 1:].sum(1).mean(),
                        trade=bank[key][q, 4].sum(),
                        double=bank[key][q, 5].sum(),
                        prior_score=loss[ref][q].mean(),
                        score=loss[key][q].mean(),
                        gain=delta.mean(),
                        nll=surprisal[key][q].mean(),
                        nll_gain=nll.mean(),
                        **stats(d.iloc[q], delta),
                    )
                )
                if scope == "all" and (ref == "product" or (task == "six" and split == "strict")):
                    print(
                        split,
                        task,
                        key,
                        ref,
                        int(hits),
                        round(loss[ref][q].mean(), 8),
                        round(loss[key][q].mean(), 8),
                        round(delta.mean(), 8),
                        round(rows[-1]["series_low"], 8),
                        round(rows[-1]["series_high"], 8),
                        round(nll.mean(), 7),
                        round(rows[-1]["trade"], 1),
                        round(rows[-1]["double"], 1),
                        flush=True,
                    )


def alerts(z, t, mask, bank, rows):
    r = z["r"][t["h"]]
    tick = z["tick"][t["h"]] + 32
    a, b, e = (t[k] for k in ("a", "b", "e"))
    ak, bk, ek, hit, receive, shot = t["clock"].T
    for task in ("trade", "double", "both"):
        other = ek if task == "trade" else bk if task == "double" else np.minimum(ek, bk)
        yes = (ak < 999) & (other < 999)
        due = np.maximum(ak, other)
        for model in ("joint", "product", "constant"):
            score = projections(bank[model], task)[:, 1]
            peak = np.zeros(r.max() + 1)
            np.maximum.at(peak, r[mask], score[mask])
            for label, level in [("first", cut) for cut in (0.025, 0.05, 0.1, 0.2)] + [
                ("volume100", np.sort(peak)[-100])
            ]:
                q = np.flatnonzero(mask & (score >= level))
                if not len(q):
                    continue
                order = q[np.lexsort((a[q], -score[q], tick[q], r[q]))]
                ix = order[np.unique(r[order], return_index=True)[1]]
                good = ix[yes[ix]]
                lag = due[good] / 64
                rows.append(
                    dict(
                        task=task + "_alert",
                        model=model,
                        split="strict",
                        scope=label,
                        threshold=level,
                        n=len(ix),
                        hits=len(good),
                        rate=yes[ix].mean(),
                        forecast=score[ix].mean(),
                        lead=np.median(lag) if len(lag) > 0 else np.nan,
                        second=(lag >= 1).sum(),
                        after=(ak[good] < other[good]).sum(),
                        before=(ak[good] > other[good]).sum(),
                        during=(hit[good] < ak[good]).sum(),
                    )
                )
                if label == "volume100":
                    print(
                        "volume",
                        task,
                        model,
                        len(good),
                        round(score[ix].sum(), 1),
                        round(rows[-1]["lead"], 3),
                        flush=True,
                    )
        if task == "both":
            continue
        p = projections(bank["joint"], task)[:, 1]
        prior = projections(bank["product"], task)[:, 1]
        events = dict(before=yes & (hit < ak), after=yes & (hit > ak), miss=~yes)
        if task == "double":
            events = dict(first=yes & (ak < bk), reverse=yes & (ak > bk), miss=~yes)
        for k, flag in events.items():
            q = np.flatnonzero(mask & flag)
            for i in q[np.argsort(-p[q])[:2]]:
                row = z["frame"].iloc[t["h"][i]]
                print(
                    "case",
                    task,
                    k,
                    r[i],
                    tick[i],
                    row.demo,
                    row["round"],
                    "A,B,E",
                    a[i],
                    b[i],
                    e[i],
                    "fired",
                    t["fire"][i, :2, 4:].sum(1),
                    round(prior[i], 5),
                    round(p[i], 5),
                    "ak,bk,ek,hit,receive,shot",
                    t["clock"][i],
                    flush=True,
                )


def activated(z, t, base, rows):
    """A separate live update when E actually kills A."""
    from quincecue16 import odds

    ak = t["clock"][:, 0]
    with np.load(OUT / "popfire-local.npz") as file:
        ev = file["events"]
    alive = []
    summary = []
    names = ["B", "previous", "alternate"]
    observed = {k: [] for k in names}
    truth = []
    for k in np.flatnonzero(ak < 96):
        h = t["h"][k]
        r = z["r"][h]
        tick = z["tick"][h] + 32
        when = ak[k]
        if z["remaining"][h] <= 32 + when:
            continue
        lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
        _, at, i, j, gun, kind, hp = ev[lo:hi].T
        a, b, c, e = (t[key][k] for key in ("a", "b", "c", "e"))
        if not t["spare"][k]:
            c = b
        dt = at - tick
        lost = (kind == 1) & (dt > 0) & (dt <= when)
        if (lost & ((j == b) | (j == e))).any():
            continue
        alive.append(k)
        hurt = (kind == 0) & (gun == 1) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        fire = (kind == 2) & (gun == 1)
        after = (dt > when) & (dt <= 96)

        def delay(event, after=after, dt=dt, when=when):
            return (dt[event & after] - when).min(initial=999)

        truth.append(
            [
                delay((kind == 1) & (gun == 1) & (i == b) & (j == e)),
                delay((kind == 1) & (gun == 1) & (i == e) & (j == b)),
                delay(hurt & (i == b) & (j == e)),
            ]
        )
        live = (dt > 0) & (dt <= when)
        initial = dt[live & hurt & (i == e) & (j == a)].min(initial=when)
        summary.append(
            [
                when,
                np.log(97 - when),
                hp[live & hurt & (j == b)].sum(),
                hp[live & hurt & (j == e)].sum(),
                (live & fire & (i == e)).sum(),
                (live & fire & (i == a)).sum(),
                when - initial,
            ]
        )
        for model, s, end in zip(names, (b, b, c), (when, 0, when), strict=True):
            band = (dt > end - 32) & (dt <= end)
            shots = band & fire & (i == s)
            poke = band & hurt & (i == s) & (j == e)
            counter = band & hurt & (i == e) & (j == s)
            observed[model].append(
                [
                    shots.sum(),
                    (dt[shots] - end + 32).max(initial=0),
                    counter.any(),
                    poke.any(),
                    (dt[poke] - end + 32).max(initial=0),
                    hp[poke].sum(),
                ]
            )
    ix = np.array(alive)
    state = np.asarray(summary)
    dt = np.asarray(truth)
    y = dt < 999
    np.testing.assert_array_equal(y[:, 0], t["dyad"][ix] == 1)
    np.testing.assert_array_equal(y[:, 1], t["dyad"][ix] == 2)
    h = t["h"][ix]
    keep = z["frame"].iloc[h]
    r = z["r"][h]
    start = z["tick"][h] + 32
    update = start + ak[ix]
    order = np.lexsort((t["b"][ix], start, update, r))
    unique = np.zeros(len(ix), bool)
    unique[order[np.unique(np.c_[r[order], update[order]], axis=0, return_index=True)[1]]] = True
    print("unique", int(unique.sum()), y[unique].sum(0), flush=True)
    prior = np.c_[base[ix], state[:, :2]]
    common = np.c_[base[ix], state]
    who = np.asarray(observed["B"])
    inputs = dict(
        clock=prior,
        state=common,
        pace=np.c_[common, who[:, :3]],
        fresh=np.c_[common, who],
        previous=np.c_[common, np.asarray(observed["previous"])],
        alternate=np.c_[common, np.asarray(observed["alternate"])],
    )
    print("activated", len(h), y.sum(0), "recent", (who[:, 3] > 0).sum(), flush=True)
    for split in z["train"]:
        train = z["train"][split][:, h]
        held = z["test"][split][:, h]
        valid = held.any(0)
        for col, key in enumerate(("trade", "repeat", "hit")):
            truth = y[:, col]
            bank = {k: np.zeros(len(h)) for k in inputs if split == "strict" or k in ("fresh", "pace", "state")}
            for tr, te in zip(train, held, strict=True):
                if not te.any():
                    continue
                for name, p in bank.items():
                    p[te] = odds(inputs[name], tr, te, truth, penalty=160)
            p = bank["fresh"]
            flags = dict(
                all=valid,
                unique=valid & unique,
                shoot=valid & (who[:, 0] > 0),
                earlier=valid & (who[:, 3] > 0),
                clear=valid & (who[:, 3] == 0),
                spare=valid & t["spare"][ix],
                quiet=valid & t["quiet"][ix],
            )
            for ref, b in bank.items():
                if ref == "fresh":
                    continue
                for scope, q in flags.items():
                    if scope != "all" and not (
                        split == "strict"
                        and (ref == "state" or scope == "unique" or (ref == "alternate" and scope == "spare"))
                    ):
                        continue
                    gain = (truth[q] - b[q]) ** 2 - (truth[q] - p[q]) ** 2
                    rows.append(
                        dict(
                            task=key + "_update",
                            split=split,
                            scope=scope,
                            model="fresh",
                            ref=ref,
                            n=q.sum(),
                            hits=truth[q].sum(),
                            rate=truth[q].mean(),
                            forecast=p[q].mean(),
                            prior=b[q].mean(),
                            prior_score=((truth[q] - b[q]) ** 2).mean(),
                            score=((truth[q] - p[q]) ** 2).mean(),
                            gain=gain.mean(),
                            **stats(keep.iloc[q], gain),
                        )
                    )
                    if scope == "all" and (split == "strict" or ref == "state"):
                        print(
                            "updated",
                            split,
                            key,
                            ref,
                            len(gain),
                            round(rows[-1]["score"], 6),
                            round(gain.mean(), 6),
                            round(rows[-1]["series_low"], 6),
                            round(rows[-1]["series_high"], 6),
                            flush=True,
                        )
            if split != "strict":
                continue
            tick = update
            for name in ("fresh", "state", "pace"):
                pred = bank[name]
                for level in (0.10, 0.2, 0.3):
                    q = np.flatnonzero(valid & (pred >= level))
                    if not len(q):
                        continue
                    order = q[np.lexsort((t["b"][ix[q]], -pred[q], tick[q], r[q]))]
                    sel = order[np.unique(r[order], return_index=True)[1]]
                    good = sel[truth[sel]]
                    lead = dt[good, col] / 64
                    rows.append(
                        dict(
                            task=key + "_live",
                            split=split,
                            scope="first",
                            model=name,
                            threshold=level,
                            n=len(sel),
                            hits=len(good),
                            rate=truth[sel].mean(),
                            forecast=pred[sel].mean(),
                            lead=np.median(lead) if len(good) else np.nan,
                            second=(lead >= 1).sum(),
                        )
                    )
            if key == "trade":
                for ok in (truth, ~truth):
                    q = np.flatnonzero(ok & valid & (who[:, 3] > 0))
                    for j in q[np.argsort(-p[q])[:2]]:
                        print(
                            "live",
                            r[j],
                            tick[j],
                            t["a"][ix[j]],
                            t["b"][ix[j]],
                            t["e"][ix[j]],
                            who[j],
                            dt[j],
                            round(bank["state"][j], 4),
                            round(p[j], 4),
                            flush=True,
                        )


def main():
    z, x, t = cohort()
    now = collect(z, t)
    base, variants, flags = design(z, x, t, frames(z, x), now)
    d = z["frame"].iloc[t["h"]]
    rows = []
    summaries(d, t, flags, rows)
    for split in z["train"]:
        mask, bank = forecasts(z, t, base, variants, split)
        report(d, split, mask, t, bank, flags, rows)
        if split == "strict":
            alerts(z, t, mask, bank, rows)
    activated(z, t, base, rows)
    pd.DataFrame(rows).to_csv(OUT / "heathercue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
