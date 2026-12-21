"""Post-plant step and shot responses on development replays.

Use the first step and first firearm discharge per emitter at or after
plant +65 ticks after 32 previous ticks without that kind of emission
by that player. Forecast at cue +31 ticks, keeping live emitters with a
live opponent. Reaction is tick -1 to +31. Compare -33 to -1 and -65 to
-33, and cyclically substitute another surviving opponent. This studies
survivors after the earliest replies. A step message and a distance
threshold never establish audibility, perception or intent.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from fuseclock16 import rounds
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays
from replyturn16 import race
from rotateroute16 import bootstrap

LAGS = np.array([-65, -33, -1, 0, 15, 31])
CACHE = OUT / "anchorcue-local.npz"


def extract(d):
    with np.load(OUT / "fusekit-local.npz") as z:
        clock = dict(zip(z["r"], z["clock"], strict=True))
        check = dict(zip(z["r"], z["tick"], strict=True))
    with np.load(OUT / "fusecover-events-local.npz") as f:
        assert len(f["done"]) == 83
        r, t, a, b, gun, death = f["events"].T
    log = {}
    for key in r:
        log.setdefault(key, [])
    for ix in np.flatnonzero((a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (death == 0)):
        log[r[ix]].append((t[ix], a[ix], b[ix]))
    table = []
    for key, start, bomb, x, e in rounds(d):
        assert check[key] == start
        # Hold last prior pose if every player is missing at a tick.
        for k in np.flatnonzero((x == 0).all((1, 2))):
            assert k > 0
            x[k] = x[k - 1]
        n = len(x)
        if n < 66:
            continue
        dmg = np.array(log.get(key, []), int).reshape(-1, 3)
        stamp, attacker, target = dmg.T
        for gun, channel in enumerate([6, 4]):
            c = e[:, :, channel].astype(int)
            sums = np.vstack([np.zeros(10, int), c.cumsum(0)])
            match = c[65:] & (sums[65:n] == sums[33 : n - 32])
            for source in np.flatnonzero(match.any(0)):
                cue = 65 + match[:, source].argmax()
                now = cue + 31
                if now >= n:
                    continue
                live = x[now, :, 0] > 0
                opp = live & (np.arange(10) // 5 != source // 5)
                if not live[source] or not opp.any():
                    continue
                samples = x[cue + LAGS]
                pose = np.zeros((len(LAGS), 10, 12), "f")
                pose[:, :, :5] = samples[:, :, 2:7]
                pose[:, :, 5] = samples[:, :, 0]
                pose[:, :, 11] = samples[:, :, 7]
                assert (pose[:, live, 5] > 0).all()
                counts = e[cue - 32 : now + 1, :][:, :, [4, 6]].reshape(2, 32, 10, 2).sum(1)
                lag = stamp - now
                prior = (lag >= -63) & (lag <= 0)
                back = attacker == source
                harm = target == source
                impact = np.zeros((10, 2), bool)
                impact[target[prior & back], 1] = True
                impact[attacker[prior & harm], 0] = True
                direct = (back | harm) & (lag > 0) & (lag <= 192)
                outcome = np.zeros((10, 2), bool)
                wait = lag[direct].min(initial=999)
                ties = False
                if wait <= 192:
                    h = direct & (lag == wait)
                    outcome[target[h & back], 1] = True
                    outcome[attacker[h & harm], 0] = True
                    assert not (outcome.any(1) & ~opp).any()
                    if outcome.sum() > 1:
                        ties = True
                        outcome[:] = False
                future = e[now + 1 : now + 193, :, 4]
                nextshot = np.full(10, 999, int)
                if len(future):
                    sel = future.any(0)
                    nextshot[sel] = np.argmax(future[:, sel], 0) + 1
                table.append(
                    dict(
                        r=key,
                        start=start,
                        bomb=bomb,
                        age=cue,
                        gun=gun,
                        j=source,
                        x=pose,
                        live=live,
                        opp=opp,
                        outcome=outcome,
                        wait=wait,
                        tied=ties,
                        nextshot=nextshot,
                        past=counts,
                        hurt=impact,
                        clock=clock[key] + cue / 64,
                        active=e[cue, :, [4, 6]].sum(),
                    )
                )
    z = {k: np.stack([item[k] for item in table]) for k in table[0]}
    print("retained", np.bincount(z["gun"]), flush=True)
    frame = d.iloc[np.repeat(z["r"], len(LAGS))].reset_index(drop=True)
    t = (z["clock"][:, None] + LAGS / 64).ravel()
    wall, smoke = rays(frame, z["x"].reshape(-1, 10, 12), t)
    z["clear"] = (wall & ~smoke).reshape(len(table), len(LAGS), 10, 10)
    z["smoke"] = smoke.reshape(len(table), len(LAGS), 10, 10)
    np.savez_compressed(CACHE, **z)
    return z


def load(d):
    if not CACHE.exists():
        return extract(d)
    with np.load(CACHE) as f:
        return dict(f)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(x, y):
    return (x * y).sum(-1)


def unit(x):
    return x / norm(x)[..., None].clip(min=1)


def direction(a):
    yaw = np.deg2rad(a[..., 3])
    return np.stack((np.cos(yaw), np.sin(yaw)), -1)


def angle(a, vec):
    return np.rad2deg(np.arccos(dot(direction(a), vec).clip(-1, 1)))


def design(z):
    g, i = np.where(z["opp"])
    j = z["j"][g]
    alt = rotate(z["live"])[g, i]
    a = z["x"][g, :, i]
    b = z["x"][g, :, j]
    peer = z["x"][g, :, alt]
    bomb = z["bomb"][g]
    gun = z["gun"][g].astype(bool)
    dist = norm(a[:, 3, :3] - b[:, 3, :3])
    near = dist <= 1100
    weight = np.exp(-dist / 700)
    ray = z["clear"][g, :, i, j]
    reverse = z["clear"][g, :, j, i]
    hidden = ~ray[:, 2:].any(1)
    emissions = z["past"]
    own = emissions[g, :, i]
    rival = emissions[g, :, j]
    contact = z["hurt"][g, i]
    v = unit(b[:, 2, :2] - a[:, 2, :2])
    origin = unit(bomb[:, :2] - a[:, 2, :2])
    close = 1 - dot(origin, v)

    def response(x, start, end):
        aa = angle(x[:, start], v)
        bb = angle(x[:, end], v)
        aa_base = angle(x[:, start], origin)
        bb_base = angle(x[:, end], origin)
        step = x[:, end, :2] - x[:, start, :2]
        return np.c_[
            aa - bb,
            dot(step, v),
            aa_base - bb_base,
            dot(step, origin),
            norm(step),
            np.exp(-bb / 20) - np.exp(-aa / 20),
            aa,
            bb,
        ]

    post = response(a, 2, 5)
    before = response(a, 1, 2)
    early = response(a, 0, 1)
    wrong = response(peer, 2, 5)

    def pair(x, y):
        span = y[:, :3] - x[:, :3]
        dy = unit(span[:, :2])
        proximity = np.exp(-norm(span) / 600)
        return proximity, np.exp(-angle(x, dy) / 20), np.exp(-angle(y, -dy) / 20)

    reach, face, threat = pair(a[:, 5], b[:, 5])
    source = angle(b[:, 2], -v)
    held = angle(a[:, 2], v)
    gap = norm(a[:, 5, :3] - bomb)
    oppgap = norm(b[:, 5, :3] - bomb)
    move = a[:, 5, :2] - a[:, 2, :2]
    other = b[:, 5, :2] - b[:, 2, :2]
    state = np.c_[
        gun,
        i < 5,
        z["age"][g] / 640,
        z["opp"][g].sum(1),
        z["live"][g].sum(1),
        a[:, 5, 5] / 100,
        b[:, 5, 5] / 100,
        reach,
        reach**2,
        weight,
        np.exp(-gap / 800),
        np.exp(-oppgap / 800),
        face,
        threat,
        face * threat,
        reach * face,
        reach * threat,
        ray[:, -1],
        reverse[:, -1],
        ray[:, -1] * face,
        reverse[:, -1] * threat,
        z["smoke"][g, 5, i, j],
        ray[:, :4].any(1),
        reverse[:, :4].any(1),
        contact,
        own.reshape(len(g), -1),
        rival.reshape(len(g), -1),
        norm(move) / 125,
        norm(other) / 125,
        dot(move, v) / 125,
        dot(other, -v) / 125,
        dot(move, origin) / 125,
        close,
    ]

    def signed(q, mask):
        u = q[:, 0] / 90
        w = q[:, 1] / 125
        return np.c_[
            u, q[:, 5], q[:, 2] / 90, q[:, 3] / 125, q[:, 4] / 125, u * mask, w * mask, u * close, q[:, 5] * mask
        ]

    def estimates(s):
        return np.c_[state, near, near * gun, near * face, near * threat, np.exp(-source / 20), s]

    actual = signed(post, near)
    forms = dict(
        state=state,
        range=estimates(np.zeros(len(g))),
        actual=estimates(actual),
        prior=estimates(signed(before, near)),
        wrong=estimates(signed(wrong, near)),
        unmasked=estimates(signed(post, False)),
        cue=estimates(np.c_[actual, np.exp(-held / 20), post[:, 5] * (~gun), post[:, 5] * gun * near]),
    )

    # Use matched distances and headings for a simple projected-position
    # control. These are free-space forecasts, not simulated path clearance.
    def project(p, q):
        c = a[:, 5].copy()
        f = b[:, 5].copy()
        c[:, :2] += p
        f[:, :2] += q
        prox, look, risk = pair(c, f)
        return np.c_[prox, look, risk, look * risk, look * weight, risk * weight]

    prediction = project(move, other)
    forms["project"] = estimates(prediction)
    forms["reverse"] = estimates(project(-move, -other))
    forms["peer"] = estimates(project(peer[:, 5, :2] - peer[:, 2, :2], other))
    forms["combined"] = estimates(np.c_[prediction, actual])
    quiet = ~own[:, :, 0].any(1) & ~contact.any(1) & (a[:, 1, 5] == a[:, 5, 5])
    return (
        g,
        i,
        forms,
        dict(
            post=post,
            before=before,
            early=early,
            wrong=wrong,
            gun=gun,
            hidden=hidden,
            quiet=quiet,
            near=near,
            dist=dist,
            opposed=close > 0.5,
            view=held,
            source=source,
        ),
    )


def paired(d, z, g, m, rows):
    # Equal weight to every qualifying emission. Compare surviving
    # recipients on either side of the radius at the same tick.
    hi = m["near"]
    post = m["post"]
    prior = m["before"]
    early = m["early"]
    gun = m["gun"]
    for kind, flag in [("shot", gun), ("step", ~gun)]:
        for scope, mask in dict(
            all=flag,
            blocked=flag & m["hidden"],
            quiet=flag & m["hidden"] & m["quiet"],
            border=flag & m["hidden"] & (abs(m["dist"] - 1100) <= 300),
            divergent=flag & m["hidden"] & m["opposed"],
        ).items():
            by = []
            for take in (mask & hi, mask & ~hi):
                count = np.bincount(g, take, minlength=len(z["r"]))
                by.append(count)
            both = (by[0] > 0) & (by[1] > 0)
            if both.sum() < 15:
                continue
            stats = bootstrap(d, z["r"][both])
            for idx, name in [(0, "turn"), (1, "forward"), (2, "turn_bomb"), (3, "forward_bomb")]:
                for metric, value in dict(
                    adjusted=post[:, idx] - 2 * prior[:, idx] + early[:, idx],
                    change=post[:, idx] - prior[:, idx],
                    pre=prior[:, idx] - early[:, idx],
                    post=post[:, idx],
                ).items():
                    rates = []
                    for k, take in enumerate([mask & hi, mask & ~hi]):
                        amt = np.bincount(g, take * value, minlength=len(both))
                        rates.append(amt[both] / by[k][both])
                    a, b = rates
                    rows.append(
                        dict(
                            task=name,
                            scope=scope,
                            cue=kind,
                            model=metric,
                            n=both.sum(),
                            score=a.mean(),
                            base=b.mean(),
                            **stats(a - b),
                        )
                    )


def edge(d, z, g, m, rows):
    # Local linear discontinuity at the nominal step threshold and two
    # false thresholds. Piecewise slopes, fixed 300-unit half bandwidth.
    # Refit each series resample from grouped sufficient statistics.
    for gun in [False, True]:
        for cut in [800, 1100, 1400]:
            u = (m["dist"] - cut) / 300
            take = (m["gun"] == gun) & m["hidden"] & (abs(u) <= 1)
            x = u[take]
            mask = x <= 0
            if min(mask.sum(), (~mask).sum()) < 50:
                continue
            X = np.c_[np.ones(len(x)), x, mask, x * mask]
            codes = pd.factorize(d.series.iloc[z["r"][g[take]]])[0]
            n = codes.max() + 1
            design = np.zeros((n, 4, 4))
            np.add.at(design, codes, X[:, :, None] * X[:, None, :])
            boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=2000)
            A = (boot @ design.reshape(n, -1)).reshape(-1, 4, 4)
            for idx, name in [(0, "turn"), (1, "forward")]:
                for key, delta in [("change", m["post"] - m["before"]), ("pre", m["before"] - m["early"])]:
                    y = delta[take, idx]
                    xy = np.zeros((n, 4))
                    np.add.at(xy, codes, X * y[:, None])
                    coef = np.linalg.solve(design.sum(0), xy.sum(0))
                    diff = np.linalg.solve(A, (boot @ xy)[..., None])[:, 2, 0]
                    lo, up = np.quantile(diff, [0.025, 0.975])
                    rows.append(
                        dict(
                            task=name + "_edge",
                            scope="blocked",
                            cue="shot" if gun else "step",
                            model=key,
                            n=len(y),
                            series=n,
                            cut=cut,
                            score=coef[0] + coef[2],
                            base=coef[0],
                            gain=coef[2],
                            low=lo,
                            high=up,
                        )
                    )


def predict(d, z, g, i, forms):
    folds = list(partners(d, z["r"], 0, "both", True))
    assert (sum(b.astype(int) for a, b in folds) == 1).all()
    y = z["outcome"][g, i]
    pred = {}
    for key, x in forms.items():
        p = np.zeros_like(z["outcome"], dtype=float)
        for a, b in folds:
            test = b[g]
            p[g[test], i[test]] = race(x, y, g, a, b)
        assert (p.sum((1, 2)) < 1).all()
        pred[key] = p
        print(key, flush=True)
    return pred


def first(z, ix, p):
    r = z["r"]
    order = ix[np.lexsort((-p[ix], z["age"][ix], r[ix]))]
    return order[np.unique(r[order], return_index=True)[1]]


def evaluate(d, z, g, i, m, models, rows):
    r = z["r"]
    core = r < len(load_forecasts()[0])
    hidden = np.zeros_like(z["opp"])
    hidden[g, i] = m["hidden"] & m["quiet"]
    delta = {key: p - z["outcome"] for key, p in models.items()}
    anyloss = {key: x.sum((1, 2)) ** 2 for key, x in delta.items()}
    joint = {key: anyloss[key] + (x * x).sum((1, 2)) for key, x in delta.items()}
    indices = np.arange(len(r))
    f = first(z, indices, np.zeros(len(r)))
    for scope, take in dict(
        all=indices,
        first=f,
        shot=z["gun"] == 1,
        step=z["gun"] == 0,
        core=core,
        extra=~core,
        multiple=z["opp"].sum(1) > 1,
        quiet=(hidden == z["opp"]).all(1),
    ).items():
        st = bootstrap(d, r[take])
        for task, loss in [("joint", joint), ("any", anyloss)]:
            for key, ref in [
                ("range", "state"),
                ("actual", "range"),
                ("actual", "prior"),
                ("actual", "wrong"),
                ("actual", "unmasked"),
                ("cue", "range"),
                ("project", "range"),
                ("project", "reverse"),
                ("project", "peer"),
                ("combined", "project"),
                ("combined", "actual"),
            ]:
                val = loss[key][take]
                old = loss[ref][take]
                rows.append(
                    dict(
                        task=task,
                        scope=scope,
                        n=len(val),
                        model=key,
                        ref=ref,
                        score=val.mean(),
                        base=old.mean(),
                        **st(old - val),
                    )
                )
    for key in ["range", "actual", "project", "combined"]:
        p = models[key]
        j = p.sum(2).argmax(1)
        prob = p[indices, j].sum(1)
        for scope, mask in dict(
            all=indices >= 0, step=z["gun"] == 0, shot=z["gun"] == 1, quiet=hidden[indices, j]
        ).items():
            for cut in [0.2, 0.4]:
                sel = first(z, np.flatnonzero(mask & (prob >= cut)), prob)
                if len(sel) < 10:
                    continue
                k = j[sel]
                obs = z["outcome"][sel, k]
                hit = obs.any(1)
                lead = z["wait"][sel]
                st = bootstrap(d, r[sel])
                rows.append(
                    dict(
                        task="call",
                        scope=scope,
                        model=key,
                        cut=cut,
                        n=len(sel),
                        score=hit.mean(),
                        base=prob[sel].mean(),
                        false=(~hit).sum(),
                        direction=(obs[np.arange(len(sel)), p[sel, k].argmax(1)]).sum(),
                        half=(hit & (lead >= 32)).sum(),
                        second=(hit & (lead >= 64)).sum(),
                        median=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                        **st(hit - prob[sel]),
                    )
                )
                if key == "combined" and scope == "quiet" and cut == 0.2:
                    for group in [hit & (lead >= 32), ~hit]:
                        for t in sel[group & (z["gun"][sel] == 0)][:1]:
                            loc = np.flatnonzero((g == t) & (i == j[t]))[0]
                            print(
                                "case",
                                t,
                                (z["age"][t] + 31) / 64,
                                z["j"][t],
                                j[t],
                                m["dist"][loc],
                                m["before"][loc, 0],
                                m["post"][loc, 0],
                                prob[t],
                                z["outcome"][t, j[t]],
                                z["wait"][t],
                                flush=True,
                            )


def warning(d, z, g, i, m, models, forms, rows):
    """A delayed target counts early first hits, ambiguous ties and endings as failures.
    Compare at fixed cuts and a fixed per-round first eligible cue (no future ranking).
    Series intervals hold the fitted probabilities fixed.
    """
    r = z["r"]
    hit = z["outcome"]
    delayed = hit & (z["wait"][:, None, None] >= 32)
    late = predict(d, dict(z, outcome=delayed), g, i, {k: forms[k] for k in ("state", "combined")})
    ids = np.arange(len(r))
    risk = {"urgent": models["state"], **late}
    one = first(z, ids, np.zeros(len(r)))
    for tag, sel in [("all", ids), ("first", one), ("step", ids[z["gun"] == 0]), ("shot", ids[z["gun"] == 1])]:
        st = bootstrap(d, r[sel])
        for task in ("warning", "watch"):
            scores = {}
            for key, p in risk.items():
                name = p[sel].sum(-1).argmax(1)
                if task == "warning":
                    delta = (p[sel] - delayed[sel]).sum(2)
                    scores[key] = delta.sum(1) ** 2 + (delta * delta).sum(1)
                else:
                    scores[key] = delayed[sel, name].any(1).astype(float)
            for test, ref in [("state", "urgent"), ("combined", "state")]:
                u, v = scores[test], scores[ref]
                rows.append(
                    dict(
                        task=task,
                        scope=tag,
                        n=len(u),
                        model=test,
                        ref=ref,
                        score=u.mean(),
                        base=v.mean(),
                        **st(v - u if task == "warning" else u - v),
                    )
                )
    alerts = {}
    for key, p in risk.items():
        name = p.sum(2).argmax(1)
        prob = p[ids, name].sum(1)
        for cut in [0.1, 0.15, 0.2, 0.3, 0.4]:
            sel = first(z, np.flatnonzero(prob >= cut), prob)
            if len(sel) < 10:
                continue
            k = name[sel]
            obs = delayed[sel, k].any(1)
            lead = z["wait"][sel]
            actual = hit[sel, k].any(1)
            stamps = np.full(len(one), -1)
            result = np.zeros(len(one))
            match = np.searchsorted(np.unique(r), r[sel])
            stamps[match] = z["age"][sel]
            result[match] = obs
            alerts[key, cut] = stamps, result
            st = bootstrap(d, r[sel])
            rows.append(
                dict(
                    task="warning_call",
                    scope="all",
                    model=key,
                    cut=cut,
                    n=len(sel),
                    score=obs.mean(),
                    base=prob[sel].mean(),
                    false=(~obs).sum(),
                    early=(actual & ~obs).sum(),
                    half=obs.sum(),
                    second=(obs & (lead >= 64)).sum(),
                    median=np.median(lead[obs]) / 64 if obs.any() else np.nan,
                    **st(obs.astype(float)),
                )
            )
            if key == "state" and cut == 0.15:
                for group in [obs & (lead >= 64), ~actual]:
                    for t in sel[group & (z["gun"][sel] == 0)][:1]:
                        loc = np.flatnonzero((g == t) & (i == name[t]))[0]
                        print(
                            "early example",
                            t,
                            (z["age"][t] + 31) / 64,
                            z["j"][t],
                            name[t],
                            m["dist"][loc],
                            m["hidden"][loc],
                            m["quiet"][loc],
                            m["before"][loc, 0],
                            m["post"][loc, 0],
                            prob[t],
                            z["outcome"][t, name[t]],
                            z["wait"][t],
                            flush=True,
                        )

    # Exploratory near-coverage comparisons. No threshold fitting in a fold,
    # but inspected these cut pairs after seeing aggregate alert volumes.
    # Uncalled rounds count zero, so reported gain is yield per eligible round.
    unique = np.unique(r)
    for key in ["state", "combined"]:
        for cut, ref in [(0.1, 0.15), (0.15, 0.30), (0.2, 0.40)]:
            u, a = alerts[key, cut]
            v, b = alerts["urgent", ref]
            ok = (u >= 0) & (v >= 0)
            for scope, sub in [("eligible", unique >= 0), ("both", ok)]:
                stats = bootstrap(d, unique[sub])
                rows.append(
                    dict(
                        task="yield",
                        scope=scope,
                        model=key,
                        ref="urgent",
                        n=sub.sum(),
                        cut=cut,
                        other_cut=ref,
                        score=a[sub].mean(),
                        base=b[sub].mean(),
                        earlier=(ok & (u < v)).sum(),
                        later=(ok & (u > v)).sum(),
                        new=((u >= 0) & (v < 0)).sum(),
                        lost=((u < 0) & (v >= 0)).sum(),
                        **stats(a[sub] - b[sub]),
                    )
                )


def main():
    d = development()[0]
    z = load(d)
    g, i, forms, m = design(z)
    rows = []
    paired(d, z, g, m, rows)
    edge(d, z, g, m, rows)
    pred = predict(d, z, g, i, forms)
    evaluate(d, z, g, i, m, pred, rows)
    warning(d, z, g, i, m, pred, forms, rows)
    pd.DataFrame(rows).to_csv(OUT / "anchorcue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
