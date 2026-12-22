"""Sugilite. Do coordinated throws precede a supported approach to the objective?

One vote per eligible regular development preplant pause. Require a live
carrier outside the zone, 450 to <1800 route units from the nearer site,
one living teammate and one living opponent. Freeze that site for the
next five seconds. Supported access means any living T carrying the C4
and a second living T both within 650 route units at +5s. Count earlier
plants as successes regardless of support, early ends without plants as
misses. Secondary outcomes are any plant by 15s and T round victory.
Exploratory named access requires both the original carrier still holding
the C4 and the nearest-to-site teammate together inside that range at
+5s during continued preplant play. Early plants are misses for this
stricter target. Not_there requires the initial carrier >650 away.

Primary compares corridor with raw for access on strict folds. Raw
includes progress, posture, player and defender resources, prior cue
and action counts, remaining flash, open and screened defender probes.
Counts adds active and <5s smoke counts plus the number of distinct
recipients per throwing side of recent flashes. Corridor adds
smoke proximity to the carrier and closest escort's site routes, its
timing, and recent flash recipients. Other uses routes to the other
site. Old moves the five-second smoke age window to 5..10s. Shift
rotates flash recipients among living teammates. Single component
ablations and split transfers are exploratory. Smokes use recorded
detonations, capped at 23s and removed on observed expiry. Flash links
are unique detonation and onset coincidences in the past two seconds.
No future pose, utility outcome or expiry enters the model. Selection
uses current information only. Geometry is a spectator proxy for an
opportunity. No inference about sight, coordination, intention or cause.

Exploratory follow-ups after comparing the initial models. Gear includes
the active weapon type, gun readiness and grenade inventory. Supplies
adds Counts to Gear. Issue counts living players losing a smoke and
players losing a flash over the last four seconds. Exclude decreases
if any teammate gains that item in the same half-second sample. Launch
and Stale use Issue at 0..4 or 4..8s over Supplies. Sequence tests the
role of the player losing either item, readiness and teammates advancing
with guns. Peer rotates loss flags within teams. Earlier lags by 4s.
Unobserved transfers and pickups can mimic utility release.

Bloom keeps the active and fresh smoke counts. Stored, Fresh, Exposed
and Unfocused use all active smokes, only fresh smokes, flash recipients
or side-blind smokes respectively. Stale_cloud replaces fresh smoke
counts with those 5 to <10s old. Deploy and Alternate add Bloom and
Stale_cloud to Gear. Single-side variants and opposite timing are
diagnostics. Response tests T smoke and CT flash versus CT smoke and
T flash (Opposite), motivated by attacks and defensive responses.
Exploratory, no independent validation. Strict holds out event, both
teams and map. Ties in escort distance use initial roster order.

Outer training only, ridge logistic regression on standardized inputs.
Each extension takes one joint Newton step from the base optimum.
First and probability alerts take one earliest qualifying pause per
round, separately per model. Positive gains lower Brier. Whole-series
paired intervals hold fits fixed and omit selection uncertainty.
Development panels overlap. No held scores used in training.
"""

import numpy as np
import pandas as pd
from commitwave16 import data
from ebonycue16 import events
from history16 import OUT, development
from irokocue16 import logistic
from islegrid16 import SPLITS
from scipy.special import expit
from tidetail16 import intervals


def inputs():
    d, h = development()[:2]
    g, t = data()
    with np.load(OUT / "oakgrid-local.npz") as f:
        o = {q: f[q] for q in ("r", "group", "focus", "known", "site", "aux", "near")}
        cv = {s: [f[s + "_" + q] for q in ("train", "test")] for s in SPLITS}
    np.testing.assert_array_equal(g["r"], o["r"])
    c = g["carrier"]
    live = g["live"]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[g["r"], -1].astype(bool)
    dist = (o["near"] * c).sum(1)
    k = np.flatnonzero(
        c.any(1) & ~(zone & c).any(1) & (live[:, :5].sum(1) >= 2) & live[:, 5:].any(1) & (dist >= 450) & (dist < 1800)
    )
    assert o["known"][k].all()
    cv = {s: [a[:, k] for a in v] for s, v in cv.items()}
    r = o["r"][k]
    frame = d.iloc[r].reset_index(drop=True)
    n = len(k)
    row = np.arange(n)
    s = (o["focus"][k] != t["site"][k]).astype(int)
    route = g["route"][k, s]
    np.testing.assert_allclose(route, o["near"][k])
    live = live[k]
    c = c[k]
    holder = c.argmax(1)
    other = live & ~c
    escort = np.where(other[:, :5], route[:, :5], np.inf).argmin(1)
    near = np.exp(-route / 850) * live
    far = np.exp(-g["route"][k, 1 - s] / 850) * live
    speed = g["stride"][k, -1]
    move = g["step"][k, s, -1]
    align = g["align"][k, s]
    health = g["health"][k]
    gear = g["gear"][k]
    sight = g["signals"][k, 1]
    clock = g["clock"][k] / 100.0
    impairment = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1]
    xyz = h[r, -1, :, :3]
    separation = np.linalg.norm(xyz - xyz[row, holder, None], axis=-1)
    with np.load(OUT / "passagecross-local.npz") as f:
        np.testing.assert_array_equal(f["r"][k], r)
        way = f["xyz"][k]
        guard = f["wall"][k, s]
        smoke = f["smoke"][k, s]
        active = guard & f["gate"][k, s] & (f["ready"][k] & ~f["blind"][k])[:, None, :, None]
        aim = f["now"][k, s] * guard

    def team(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    def pair(x):
        return x[row[:, None], np.c_[holder, escort]]

    base = np.c_[
        clock,
        clock**2,
        clock > 0.8,
        team(live),
        team(health),
        team(gear),
        team(near),
        team(far),
        team(near**2),
        team(near * move),
        team(near * speed),
        team(near * align[..., 3]),
        team(near * align[..., 0]),
        team(impairment),
        team(np.exp(-separation / 600)),
        sight.reshape(n, 2, 5, 6).sum(2).reshape(n, -1),
        pair(health),
        pair(gear),
        pair(near),
        pair(route) / 1000,
        pair(route <= 650),
        pair(move),
        pair(g["step"][k, s, 0]),
        pair(speed),
        pair(align[..., 3]),
        pair(align[..., 0]),
        pair(impairment),
        separation[row, escort] / 1000,
        pair(guard.mean((2, 3))),
        pair(smoke.mean((2, 3))),
        pair((active & ~smoke).mean((2, 3))),
        pair(aim.max((2, 3))),
        pair(aim[..., :2].max((2, 3))),
        move[row, holder] * move[row, escort],
        team(near * (move > 0.5)),
    ]

    e = events(frame)
    e = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    q = e[:, 0].astype(int)
    age = e[:, 1]
    own = e[:, 2] == 2
    flash = np.load(OUT / "flashlinks-local.npz")["age"][r]
    edges = (flash >= 0).reshape(n, 2, 5, 10).any(2)

    def sums(x):
        return np.bincount(q, x, minlength=n)

    counts = np.c_[sums(own), sums(~own), sums(own & (age < 5)), sums(~own & (age < 5)), edges.sum(2)]

    def locations(at):
        # Use end and intervening waypoints for holder and nearest escort.
        path = way[q[:, None], at[q, None], np.c_[holder, escort][q]]
        gap = np.linalg.norm(path - e[:, None, None, 3:6], axis=-1)
        prox = np.exp(-gap.min(2) / 550)
        end = np.exp(-gap[:, :, -1] / 550)
        return np.c_[prox.min(1), end.mean(1)]

    def screens(close, start):
        recent = (age >= start) & (age < start + 5)
        v = []
        for team_mask in (own, ~own):
            z = team_mask * recent
            v.extend(
                [
                    sums(team_mask * close[:, 1]),
                    sums(z * close[:, 0]),
                    sums(z * close[:, 1]),
                    sums(z * (close[:, 1] > 0.28)) >= 2,
                ]
            )
        return np.column_stack(v)

    loc = locations(s)
    screen = screens(loc, 0)
    away = screens(locations(1 - s), 0)
    old = screens(loc, 5)

    def bursts(seen):
        t, ct = seen.transpose(1, 0, 2)
        return np.c_[team(t * near), team(ct * near), pair(t), pair(ct), team(t), team(ct)]

    lit = bursts(edges)
    wrong = bursts(np.take_along_axis(edges, g["peer"][k, None, :], axis=2))

    def combo(a, b):
        return np.c_[counts, a, b, a[:, 1] * b[:, 1], a[:, 5] * b[:, 2]]

    forms = dict(
        counts=counts,
        smoke=np.c_[counts, screen],
        flash=np.c_[counts, lit],
        corridor=combo(screen, lit),
        other=combo(away, lit),
        old=combo(old, lit),
        shift=combo(screen, wrong),
    )
    # Secondary timing study. Net out simultaneous within-team transfers of
    # the same item before recording decreases among surviving teammates.
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r]
    ready = (hand[:, -1, :, 0] >= 4) & (hand[:, -1, :, 1] > 0) & (hand[:, -1, :, 2] == 0)
    item = hand[:, -1, :, 0]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, :, :, 1:6].astype(int)
    loss = -np.diff(inv, axis=1)
    entering = (loss < 0).reshape(n, 16, 2, 5, 5).any(3).repeat(5, axis=2)
    used = (loss > 0) & ~entering & live[:, None, :, None]
    smoke_flash = used[..., :2].any(-1)
    spent = smoke_flash[:, -8:].any(1)
    stale = smoke_flash[:, :8].any(1)
    role = g["peer"][k]
    wrong_spent = spent[row[:, None], role]
    stock = np.c_[team(inv[:, -1, :, 0]), team(inv[:, -1, :, 1]), team(inv[:, -1, :, 2:].sum(2))]
    equip = np.c_[pair(ready), pair(item == 2), pair(item == 1), team(ready), team(item == 2), team(item == 1), stock]

    def sequence(drop):
        # Which living player has recently lost a smoke/flash? Who is moving behind it?
        pace = (move > 0.25) & ready & live
        together = team(drop)[:, 0] * team(pace & ~drop)[:, 0]
        return np.c_[team(drop), team(drop * ready), pair(drop), team(drop * near), together]

    def histogram(period):
        return np.c_[team(used[:, period, :, 0].any(1)), team(used[:, period, :, 1].any(1))]

    pace = team(ready & (move > 0.25))[:, 0]
    forms.update(
        gear=equip,
        supplies=np.c_[equip, counts],
        issue=histogram(slice(-8, None)),
        launch=np.c_[equip, counts, histogram(slice(-8, None))],
        stale=np.c_[equip, counts, histogram(slice(None, 8))],
        sequence=np.c_[equip, counts, sequence(spent)],
        peer=np.c_[equip, counts, sequence(wrong_spent)],
        earlier=np.c_[equip, counts, sequence(stale)],
    )
    # Distinguish live signals and older throw timing after the panel screen.
    cloud = counts[:, :2]
    fresh = counts[:, 2:4]
    lag = np.c_[sums(own & (age >= 5) & (age < 10)), sums(~own & (age >= 5) & (age < 10))]
    seen = counts[:, 4:]
    forms.update(
        fresh=fresh,
        stored=cloud,
        bloom=np.c_[cloud, fresh],
        exposed=seen,
        unfocused=np.c_[cloud.sum(1), fresh.sum(1)],
        stale_cloud=np.c_[cloud, lag],
        t_only=np.c_[cloud, fresh[:, 0]],
        ct_only=np.c_[cloud, fresh[:, 1]],
        deploy=np.c_[equip, cloud, fresh],
        alternate=np.c_[equip, cloud, lag],
        response=np.c_[cloud[:, 0], fresh[:, 0], seen[:, 1]],
        opposite=np.c_[cloud[:, 1], fresh[:, 1], seen[:, 0]],
        late=np.c_[cloud[:, 0], lag[:, 0], seen[:, 1]],
    )
    site = o["site"][k]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    assert (delay > 0).all()
    np.testing.assert_array_equal(site == 4, delay <= 5)
    close = o["aux"][k, :5, 0].sum(1)
    access = (site == 4) | (np.isin(site, [2, 3]) & (close >= 2))
    cont = np.isin(site, [2, 3])
    follow = np.minimum(r + 1, len(d) - 1)
    np.testing.assert_array_equal(d.seconds.to_numpy()[follow[cont]], frame.seconds.to_numpy()[cont] + 5)
    np.testing.assert_array_equal(d["round"].to_numpy()[follow[cont]], frame["round"].to_numpy()[cont])
    still = np.load(OUT / "pressgrid-local.npz")["carrier"][follow, holder]
    named = cont & still & o["aux"][k, holder, 0] & o["aux"][k, escort, 0]
    assert np.all(access | ~named)
    labels = {"access": access, "plant": delay <= 15, "win": frame.win.to_numpy().astype(bool), "named": named}
    meta = dict(
        r=r,
        delay=delay,
        group=o["group"][k],
        holder=holder,
        escort=escort,
        site=site,
        close=close,
        screens=sums(own & (age < 5) & (loc[:, 1] > 0.28)),
        flashes=edges[:, 0, 5:].sum(1),
        dist=dist[k],
        active=counts.sum(1) > 0,
        issued=team(spent)[:, 0],
        pace=pace,
        fresh=fresh,
        reported=seen,
        lag=lag,
        carrier_dist=route[row, holder],
        escort_dist=route[row, escort],
        nearer=o["focus"][k],
    )
    return frame, base, forms, labels, cv, meta


def forecast(base, forms, labels, cv):
    n, width = base.shape
    names = list(forms)
    # Share storage for identical ablation columns to reuse cross-products.
    idx = {"raw": np.arange(1 + width)}
    lookup = {}
    cols = []
    for name in names:
        ids = []
        for x in forms[name].T:
            key = np.asarray(x, dtype=float).tobytes()
            if key not in lookup:
                lookup[key] = len(cols) + 1 + width
                cols.append(x)
            ids.append(lookup[key])
        idx[name] = np.r_[idx["raw"], ids]
    x = np.column_stack([base, *cols]).astype(float)
    assert np.isfinite(x).all()
    predictions = {label: {q: np.full(n, np.nan) for q in idx} for label in labels}
    reg = 100.0
    seen = np.zeros(n, bool)
    for a, b in zip(*cv, strict=True):
        if not b.any():
            continue
        assert not np.any((a | seen) & b)
        seen |= b
        xx = x[a]
        standardized = np.c_[np.ones(n), ((x - xx.mean(0)) / xx.std(0).clip(min=0.025)).clip(-5, 5)]
        tr, te = standardized[a], standardized[b]
        raw = tr[:, : width + 1].copy()
        for label, target in labels.items():
            y = target[a].astype(float)
            beta = logistic(raw, y, penalty=reg)
            prob = expit(raw @ beta)
            hess = tr.T @ ((prob * (1 - prob))[:, None] * tr)
            hess[1:, 1:] += np.eye(hess.shape[0] - 1) * reg
            grad = tr.T @ (y - prob)
            grad[: width + 1] = 0
            p = predictions[label]
            logit = te[:, : width + 1] @ beta
            p["raw"][b] = expit(logit)
            for name in names:
                j = idx[name]
                update = np.linalg.solve(hess[np.ix_(j, j)], grad[j])
                p[name][b] = expit(logit + te[:, j] @ update)
    return seen, predictions


def first(mask, group):
    use = np.zeros(len(mask), bool)
    eligible = np.flatnonzero(mask)
    use[eligible[np.unique(group[eligible], return_index=True)[1]]] = True
    return use


def assess(split, frame, test, predictions, labels, meta, rows):
    group = meta["group"]
    for label, p in predictions.items():
        y = labels[label].astype(float)
        comparisons = (
            [("raw", name) for name in p if name != "raw"]
            + [(ref, "corridor") for ref in ("counts", "other", "old", "shift", "smoke", "flash")]
            + [
                ("supplies", "launch"),
                ("supplies", "sequence"),
                ("peer", "sequence"),
                ("earlier", "sequence"),
                ("stale", "launch"),
                ("launch", "sequence"),
                ("gear", "supplies"),
                ("gear", "deploy"),
                ("alternate", "deploy"),
                ("bloom", "counts"),
                ("stored", "bloom"),
                ("stale_cloud", "bloom"),
                ("t_only", "bloom"),
                ("ct_only", "bloom"),
                ("unfocused", "bloom"),
                ("opposite", "response"),
                ("late", "response"),
                ("response", "counts"),
            ]
        )
        for scope, mask in dict(
            all=test,
            first=first(test, group),
            active=test & meta["active"],
            fresh=test & (meta["screens"] > 0),
            far=test & (meta["dist"] >= 950),
            not_there=test & (meta["dist"] > 650),
        ).items():
            pairs = (
                comparisons
                if scope == "all"
                else [("raw", "corridor"), ("counts", "corridor"), ("raw", "counts"), ("raw", "response")]
            )
            z = frame.iloc[mask]
            matrix = np.column_stack([(y[mask] - p[a][mask]) ** 2 - (y[mask] - p[b][mask]) ** 2 for a, b in pairs])
            ci = intervals(z, np.ones(len(z)) / len(z), matrix)
            for j, (a, b) in enumerate(pairs):
                v = p[b][mask]
                ref = p[a][mask]
                u = y[mask]
                rows.append(
                    dict(
                        split=split,
                        target=label,
                        scope=scope,
                        n=len(v),
                        rate=u.mean(),
                        mean=v.mean(),
                        base=a,
                        model=b,
                        ref=np.mean((ref - u) ** 2),
                        score=np.mean((v - u) ** 2),
                        gain=matrix[:, j].mean(),
                        **{k: arr[j] for k, arr in ci.items()},
                    )
                )
        for q in ("raw", "counts", "corridor", "response"):
            for threshold in (0.4, 0.5, 0.65):
                if label == "win" and threshold < 0.65:
                    continue
                m = first(test & (p[q] >= threshold), group)
                if not m.any():
                    continue
                delay = meta["delay"][m]
                planted = delay[delay <= 15]
                rows.append(
                    dict(
                        split=split,
                        target=label,
                        scope=f"first_{threshold}",
                        model=q,
                        n=m.sum(),
                        hits=int(y[m].sum()),
                        rate=y[m].mean(),
                        mean=p[q][m].mean(),
                        access=labels["access"][m].mean(),
                        named=labels["named"][m].mean(),
                        plant=labels["plant"][m].mean(),
                        win=labels["win"][m].mean(),
                        plant_lead=np.median(planted) if len(planted) else np.nan,
                        delayed=((delay > 5) & (delay <= 15)).sum(),
                    )
                )
            if split == "strict":
                bins = np.digitize(p[q], np.arange(0.1, 1, 0.1))
                for b in np.unique(bins[test]):
                    m = test & (bins == b)
                    rows.append(
                        dict(
                            split=split,
                            target=label,
                            scope=f"bin{b}",
                            model=q,
                            n=m.sum(),
                            hits=int(y[m].sum()),
                            rate=y[m].mean(),
                            mean=p[q][m].mean(),
                        )
                    )
        if label in ("access", "plant"):
            # First alert at 50% by either model. The same clock for both forecasts.
            ref = p["raw"]
            prob = p["counts"]
            trigger = first(test & (np.maximum(ref, prob) >= 0.5), group)
            for name, mask in dict(new=ref < 0.5, lost=prob < 0.5, both=(ref >= 0.5) & (prob >= 0.5)).items():
                chosen = trigger & mask
                if chosen.sum() < 2:
                    continue
                delta = (ref[chosen] - y[chosen]) ** 2 - (prob[chosen] - y[chosen]) ** 2
                ci = intervals(frame.iloc[chosen], np.ones(chosen.sum()) / chosen.sum(), delta[:, None])
                rows.append(
                    dict(
                        split=split,
                        target=label,
                        scope=name,
                        model="counts",
                        base="raw",
                        n=chosen.sum(),
                        rate=y[chosen].mean(),
                        hits=y[chosen].sum(),
                        mean=prob[chosen].mean(),
                        ref_mean=ref[chosen].mean(),
                        gain=delta.mean(),
                        **{k: arr[0] for k, arr in ci.items()},
                    )
                )
        if split == "strict":
            print(label, "reference", np.mean((p["raw"][test] - y[test]) ** 2))
            print(
                pd.DataFrame(rows)
                .query("split==@split and target==@label and scope=='all' and model in ['counts','bloom','corridor']")[
                    ["base", "model", "score", "gain", "series_low", "series_high"]
                ]
                .round(6)
                .to_string(index=False)
            )
            if label == "access":
                m = first(test & (p["counts"] >= 0.5), group) & (meta["fresh"][:, 0] > 0)
                for hit in (1, 0):
                    ids = np.flatnonzero(m & (y == hit))
                    for i in ids[np.argsort((p["raw"] - p["counts"])[ids])[:5]]:
                        f = frame.iloc[i]
                        print(
                            "play",
                            meta["r"][i],
                            f.demo,
                            f["round"],
                            f.seconds,
                            "T",
                            meta["holder"][i] + 1,
                            "escort",
                            meta["escort"][i] + 1,
                            "fresh",
                            meta["fresh"][i],
                            "reported",
                            meta["reported"][i],
                            "local",
                            meta["screens"][i],
                            "flash",
                            meta["flashes"][i],
                            "access",
                            int(labels["access"][i]),
                            "T nearby",
                            meta["close"][i],
                            "dist",
                            int(meta["carrier_dist"][i]),
                            int(meta["escort_dist"][i]),
                            "site",
                            meta["site"][i],
                            "plant",
                            meta["delay"][i],
                            "win",
                            f.win,
                            "same",
                            int(labels["named"][i]),
                            np.round([p[name][i] for name in ("raw", "counts", "corridor", "response")], 4),
                        )


def main():
    frame, base, forms, labels, cv, meta = inputs()
    rows = []
    for split in SPLITS:
        test, p = forecast(base, forms, labels, cv[split])
        assess(split, frame, test, p, labels, meta, rows)
        print(split, test.sum(), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "sugilitecue.csv", index=False, float_format="%.9f")
    print(
        table.query("scope=='all' and base=='raw' and model=='corridor'")[
            ["split", "target", "n", "ref", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
