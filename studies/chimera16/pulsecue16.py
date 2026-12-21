"""Redirects from a clear, impaired or recently lost angle. Development only.

Use the same starts and B switches as prismcue16. A is best aligned by
yaw, not a claim that A was the focus. Keep starts with an otherwise
open A (static ray plus FOV), any residual flash estimate on actor,
or a transition from potential A sight to no sight in half a second.
Impaired means an otherwise open A obscured by smoke or flash. Flash
alone can include a wall. B is the nearest hidden off-axis opponent,
selected without using sound. Guns are releases without a hearing
model, steps use latest player_sound radius plus interpolated position.
Missing demo steps are zero in the main fits. The demo coverage flag is descriptive.
Paired step or silence rows exclude demos without recorded steps. No discharge implies only
that no firearm release was recorded in the respective half-second.
None proves perception. A lost sample is not a proven utility effect.

Switch is measured over 32 ticks from start, including nonsurvivors as
failures. Predict separately at +32 among surviving trios whether the
observer dies in the next 128 ticks through round end. Not dying includes
earlier round endings. Use every opponent and every cause in death.
Projected lines use extrapolation from the previous half second with
gapcorner16 map collision proxies, forward vs backward and lateral
alternatives. No future poses used for prediction. Historical samples
condition on the round reaching a later pause; anchor sensitivity for
death begins at that pause. These are overlapping samples. Comparisons
do not estimate the effect of choosing to turn. Ridge refits exclude
both teams, event and map. Series bootstrap intervals are pointwise,
conditional on the fitted forecasts. Positive is lower Brier for
switch, death and killer. Paired and threat rows report signed
differences. Margin fits signed choices among two hidden candidates
(the same alternatives as paired), retaining no-turn cases at zero.
Compare mean squared errors. Positive excess means observed turn
preference for emitter over alternative minus the same difference
forecast from movement, projections, visibility and recent state
without cues. Lag uses the previous bin. Fresh in margin and excess
means no previous cue of that type from either of those candidates.
No_view additionally excludes sampled teammate sight of either over
the last second, sight from either at start and any observer health
loss or discharge in the cue bin. Projected lines measure possible
exposure through static geometry and do not extrapolate smoke.

Killer predicts A, B or neither as the cause of actor death after the
response, including other killers and survival in neither. Before is
a frozen score evaluated on this same set of surviving trios. Threat
reports B minus A kill rates. Held means no switch to B, including
unrelated turns. The affected group combines obstruction of A with all
flash and loss cases. Smoke requires otherwise open A with no flash.

Paired uses prismcue16.paired unchanged in these strata. Consider
two hidden alternative directions at least 40 degrees apart and only
one emits that cue. Step excludes any discharge by either of these two.
Change measures turns to emitter versus other. Contact measures next
unique opposing counterpart in firearm damage after the half-second response.
Prior, early and later use signed cosine changes
before, during and after the cue bin, holding bearings fixed. Similar
limits range difference to 500 and angular error difference to 30 degrees.
Clean requires newly observed cue, no previous sight or reciprocal sight
at start for either, no observer gunfire or health loss during cue bin.
Strict_end adds survival. Exclude sampled teammate sight of either,
subsequent mutual sight and any observer shots or HP loss through
the response. See prismcue16 for details.
"""

import numpy as np
import pandas as pd
from crestclock16 import step_bin
from focalcue16 import events
from gapcorner16 import paths
from history16 import OUT, development
from prismcue16 import audit, design, ridge
from rotateroute16 import bootstrap


def subset(d, h):
    t, start, current, turn = design(d, h)
    audit(t)
    v = dict(np.load(OUT / "pastview-local.npz"))
    w = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    r, k, i, a, b = [t[key] for key in ("r", "k", "i", "a", "b")]
    seen = v["possible"][r, k, i, a]
    open_a = w[r, k, i, a].any(1) & v["view"][r, k, i, a]
    smoke = v["smoke"][r, k, i, a]
    flash = v["flash"][r, k, i] > 0
    lost = v["possible"][r, k - 1, i, a] & ~seen
    impaired = open_a & ~seen
    np.testing.assert_array_equal(impaired, open_a & (smoke | flash))
    use = open_a | flash | lost
    prior = v["flash"][r, k - 1, i] > 0
    t.update(
        clear=seen,
        flash=flash,
        smoke=open_a & smoke & ~flash,
        lost=lost,
        impaired=impaired,
        fresh=flash & ~prior,
        prior_flash=prior,
    )
    return [{key: x[use] for key, x in values.items()} for values in (t, start, turn)] + [current[use]]


def projections(d, h, t, paired=False):
    """Probe both cutoffs without allowing cutoff 2 to affect cutoff 1."""
    r, k, i, a, b = [t[key] for key in ("r", "k", "i", "a", "b")]
    file = OUT / ("pulsecue-dual-local.npz" if paired else "pulsecue-local.npz")
    tag = np.c_[r, k, i, a, b]
    if file.exists():
        with np.load(file) as f:
            np.testing.assert_array_equal(tag, f["tag"])
            return f["lines"]
    h = h[:, -9:]
    # Only compute rays for these triples. Use forward, reverse, lateral;
    # never use gapcorner's velocity assignment from other slots.
    copies = 1 if paired else 2
    rows = np.tile(r, copies)
    n = k if paired else np.r_[k, k + 1]
    e = np.arange(len(n))
    now = h[rows, n].copy()
    past = now.copy()
    past[:, :, :3] = (h[rows, n - 1, :, :3] + now[:, :, :3]) / 2
    who = np.tile(i, copies)
    others = np.tile(np.c_[a, b], (copies, 1))
    use = np.zeros(now.shape[:2], bool)
    use[e, who] = True
    use[e[:, None], others] = True
    now[~use, 5] = 0
    j, x, y, m = paths(d.iloc[rows].reset_index(drop=True), now, past)
    peer = np.where(x == who[j], y, x)
    idx = (peer == others[j, 1]).astype(int)
    incoming = (x != who[j]).astype(int)
    assert (peer == others[j, idx]).all()
    out = np.zeros((len(n), 2, 2, 3, 3), bool)
    out[j, idx, incoming] = np.stack([m[:, 0].any(-1), m[:, 1].any(-1), m[:, 3:].any((1, 3))], axis=1)
    lines = out if paired else out.reshape(2, len(r), 2, 2, 3, 3)
    np.savez_compressed(file, tag=tag, lines=lines)
    return lines


def death(d, t):
    r, k, i, b = [t[key] for key in ("r", "k", "i", "b")]
    f = events(d, r, k + 1, i, b)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    z = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    unit = 10_000_000
    key = (z[:, 0] * 10 + z[:, 3] + 1) * unit + z[:, 1]
    order = np.argsort(key)
    hist = np.r_[key[order], 10**16]
    query = (f["row"] * 10 + i + 1) * unit + f["time"]
    spot = np.searchsorted(hist, query, side="right")
    t["death_lag"] = np.minimum(hist[spot] - query, 999)
    t["dead"] = t["death_lag"] <= 128
    t["killer"] = np.where(t["dead"], np.r_[z[order, 2], -1][spot], -1)
    assert (hist[spot - 1][t["live"]] != query[t["live"]]).all()


def inputs(t, start, turn, current, lines):
    # The two cutoffs have separate covariates. Only pre_* models can
    # predict the turn. Post_* models are for later death.
    blocks = []
    keys = {}

    def add(name, x):
        if x.ndim == 1:
            x = x[:, None]
        keys[name] = np.arange(sum(m.shape[1] for m in blocks), sum(m.shape[1] for m in blocks) + x.shape[1])
        blocks.append(x)

    def ids(*names):
        return np.concatenate([keys[key] for key in names])

    regime = np.c_[t["lost"], t["impaired"], t["flash"], t["prior_flash"], t["smoke"]]
    add("context", np.c_[start["geometry"], regime])
    for j, tag in enumerate(["pre", "post"]):

        def rays(m, j=j):
            return lines[j, :, :, :, m].reshape(len(t["r"]), -1)

        add(tag, np.c_[rays(0), rays(2)])
        add(tag + "_reverse", np.c_[rays(1), rays(2)])
    for name in ["actual", "lag", "wrong", "step", "gun"]:
        x = start[name]
        width = 1 if name in ("step", "gun") else 2
        add(name, np.c_[x, (x[:, :width, None] * regime[:, None]).reshape(len(x), -1)])
    pre = {name: ids("context", "pre", name) for name in ["actual", "lag", "wrong", "step", "gun"]}
    pre.update(
        base=ids("context", "pre"), static=ids("context", "actual"), reverse=ids("context", "pre_reverse", "actual")
    )
    add("current", current)
    for name, x in turn.items():
        add(name, np.c_[x, x[:, :1] * regime])
    prefix = ("context", "pre", "current", "post")
    post = {name: ids(*prefix, "actual", name) for name in turn}
    post.update(
        base=ids(*prefix),
        actual=ids(*prefix, "actual"),
        wrong=ids(*prefix, "wrong"),
        lag=ids(*prefix, "lag"),
        static=ids("context", "current", "actual", "change"),
        reverse=ids("context", "pre_reverse", "current", "post_reverse", "actual", "change"),
    )
    return np.column_stack(blocks), pre, post


def matched(d, h, t):
    from prismcue16 import paired

    rows = []
    for key, subset in {
        "affected": t["impaired"] | t["flash"] | t["lost"],
        "flash": t["flash"],
        "smoke": t["smoke"],
        "clear": t["clear"],
    }.items():
        for row in paired(d, h, {k: v[subset] for k, v in t.items()}):
            if row["scope"] not in ("paired", "similar", "clean", "strict_end", "farther", "first"):
                continue
            if row["task"] not in ("paired_change", "paired_contact") and row["scope"] != "paired":
                continue
            row["scope"] = key + "_" + row["scope"]
            rows.append(row)
    return rows


def redirect(d, t, x, pre, post, lines):
    # Competing outcomes A and B. Signed risk contrasts after turning.
    live = t["live"]
    r = t["r"][live]
    killer = t["killer"][live]
    a = killer == t["a"][live]
    b = killer == t["b"][live]
    cue = (t["step"] | t["gun"])[live]
    moved = t["switch"][live]
    affected = (~t["clear"])[live]
    masks = dict(
        affected=affected,
        switched=affected & moved,
        held=affected & ~moved,
        switch_cue=affected & moved & cue,
        other_cue=affected & ~moved & cue,
        flash=t["flash"][live],
        smoke=t["smoke"][live],
        anchor=affected & (t["k"][live] == 7),
        clear=t["clear"][live],
        hidden_switch=affected & moved & t["unobserved"][live],
        hidden_cue=affected & moved & t["unobserved"][live] & cue,
    )
    # Incoming static paths from A and B to the observer. No smoke model
    # on these projections. Do not interpret as perception.
    line_a, line_b = lines[1, live, :, 1, 0].any(-1).T
    for tag, m in [("turn", moved), ("turn_cue", moved & cue), ("other_cue", ~moved & cue)]:
        masks[tag + "_a"] = affected & m & line_a & ~line_b
        masks[tag + "_b"] = affected & m & line_b & ~line_a
        masks[tag + "_both"] = affected & m & line_b & line_a
        masks[tag + "_neither"] = affected & m & ~line_b & ~line_a
    forms = dict(
        before=pre["actual"],
        context=post["actual"],
        projected=post["change"],
        peer=post["peer"],
        reverse=post["reverse"],
        static=post["static"],
    )
    # Neither is a competing outcome, including all survival and killers
    # other than A and B. Map clipped linear forecasts to the simplex.
    pa = ridge(d, r, x[live], a, forms)
    pb = ridge(d, r, x[live], b, forms)
    rows = []
    errors = {}
    for name in forms:
        total = (pa[name] + pb[name]).clip(min=1)
        pa[name] /= total
        pb[name] /= total
        ea = pa[name] - a
        eb = pb[name] - b
        errors[name] = ea**2 + eb**2 + (ea + eb) ** 2
    for label, mask in masks.items():
        if mask.sum() < 30:
            continue
        interval = bootstrap(d, r[mask])
        for ref in ["before", "context", "peer", "reverse", "static"]:
            if ref != "before" and label not in ("affected", "switched", "switch_cue", "anchor", "flash", "smoke"):
                continue
            name = "projected"
            p = errors[name][mask]
            q = errors[ref][mask]
            rows.append(
                dict(
                    task="killer",
                    scope=label,
                    model=name,
                    ref=ref,
                    n=mask.sum(),
                    events=(a | b)[mask].sum(),
                    by_a=a[mask].sum(),
                    by_b=b[mask].sum(),
                    prior_a=pa[ref][mask].mean(),
                    prior_b=pb[ref][mask].mean(),
                    p_a=pa[name][mask].mean(),
                    p_b=pb[name][mask].mean(),
                    base=q.mean(),
                    brier=p.mean(),
                    **interval(q - p),
                )
            )
        diff = b[mask] * 1.0 - a[mask]
        rows.append(
            dict(
                task="threat",
                scope=label,
                model="b",
                ref="a",
                n=mask.sum(),
                events=b[mask].sum(),
                rate=b[mask].mean(),
                other=a[mask].mean(),
                other_events=a[mask].sum(),
                **interval(diff),
            )
        )
    return rows


def score(d, t, x, forms, post):
    r = t["r"]
    k = t["k"]
    use = t["live"] if post else (r >= 0)
    y = t["dead"] if post else t["switch"]
    estimates = ridge(d, r[use], x[use], y[use], forms)
    pred = {key: np.full(len(r), np.nan) for key in estimates}
    for key, p in estimates.items():
        pred[key][use] = p
    raw = "change" if post else "actual"
    tests = [("actual", key) for key in ("base", "lag", "wrong")]
    tests.extend((raw, key) for key in ("static", "reverse"))
    if post:
        tests.extend(("change", key) for key in ("actual", "peer", "earlier"))
    else:
        tests.extend(("actual", key) for key in ("gun", "step"))
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    order = np.lexsort((t["i"], k, d.seconds.to_numpy()[r]))

    def first(m):
        o = order[(m & use)[order]]
        select = o[np.unique(seq[o], return_index=True)[1]]
        return np.isin(np.arange(len(r)), select)

    cue = t["step"] | t["gun"]
    impaired = t["impaired"]
    affected = impaired | t["flash"] | t["lost"]
    masks = dict(
        all=use,
        first=first(affected),
        anchor=affected & (k == 7),
        affected=affected,
        clear=t["clear"],
        lost=t["lost"],
        impaired=impaired,
        smoke=t["smoke"],
        flash=t["flash"],
        fresh=t["fresh"],
        alternative=affected & (t["c"] != t["a"]),
        no_prior=affected & (t["prior"] > 32),
        source=affected & cue,
        gun=affected & t["gun"],
        step=affected & t["step"],
        silent=affected & ~cue & t["available"],
        missing_steps=affected & ~t["available"],
    )
    if post:
        masks.update(
            switched=affected & t["switch"],
            held=affected & ~t["switch"],
            switch_cue=affected & cue & t["switch"],
            other_cue=affected & cue & ~t["switch"],
            intact=affected & t["untouched"] & t["unobserved"],
        )
    rows = []
    for label, scope in masks.items():
        m = scope & use
        if m.sum() < 50:
            continue
        j = t["b"][m]
        compare = bootstrap(d, r[m])
        for model, ref in tests:
            if label not in ("all", "affected", "impaired", "flash", "smoke", "lost", "anchor", "first") and not (
                model == raw and ref in ("actual", "base")
            ):
                continue
            p = pred[model][m]
            q = pred[ref][m]
            u = (y[m] - q) ** 2
            v = (y[m] - p) ** 2
            rows.append(
                dict(
                    task="death" if post else "switch",
                    scope=label,
                    model=model,
                    ref=ref,
                    n=m.sum(),
                    events=y[m].sum(),
                    rate=y[m].mean(),
                    estimate=p.mean(),
                    prior=q.mean(),
                    base=u.mean(),
                    brier=v.mean(),
                    by_b=(t["killer"][m] == j).sum() if post else np.nan,
                    by_a=(t["killer"][m] == t["a"][m]).sum() if post else np.nan,
                    **compare(u - v),
                )
            )
    return rows, pred


def competitors(d, h, t):
    """Predict signed turn choice, retaining cases where neither turn occurs."""
    from prismcue16 import dot, face, lock, norm, unit

    h = h[:, -9:]
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    r, k, i, a, b = [t[key] for key in ("r", "k", "i", "a", "b")]
    q = np.arange(len(r))
    x = h[r, k, i]
    to = unit(h[r, k, :, :2] - x[:, None, :2])
    dist = norm(h[r, k, :, :3] - x[:, None, :3])
    angle = np.rad2deg(np.arccos(dot(face(x)[:, None], to).clip(-1, 1)))
    ok = (np.arange(10)[None, :] // 5 != i[:, None] // 5) & (h[r, k, :, 5] > 0) & ~seen[r, k, i]
    ok &= (
        (dist <= 1600)
        & (angle >= 25)
        & (dot(to, to[q, a, None]) <= np.cos(np.deg2rad(30)))
        & (dot(to, to[q, b, None]) < np.cos(np.deg2rad(40)))
    )
    c = np.where(ok, dist, np.inf).argmin(1)
    keep = ok.any(1)
    # Pass B and C as the two projection targets. Their order is fixed
    # before observing the turn. Do not project from the later cutoff.
    p = {key: t[key][keep] for key in ("r", "k", "i")}
    p.update(a=b[keep], b=c[keep])
    probe = projections(d, h, p, True)
    msg = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    v = dict(np.load(OUT / "pastview-local.npz"))
    w = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    timing = events(d, r, k, i, b)
    previous = h[r, k - 1, i]
    end = h[r, k + 1, i]
    alive = end[:, 5] > 0

    def candidate(j, index):
        u = to[q, j]
        y = h[r, k, j]
        after = dot(face(end), u)
        turned = (after >= np.cos(np.deg2rad(20))) & (after > dot(face(end), to[q, a])) & alive
        incoming = dot(face(y), -u)
        aim = dot(face(x), u)
        now = dot(face(x) - face(previous), u)
        rel = (y[:, :2] - h[r, k - 1, j, :2]) / 125
        near = np.exp(-dist[q, j] / 750)
        geo = np.c_[
            index * np.ones(len(q)),
            near,
            near**2,
            aim,
            lock(aim),
            incoming,
            lock(incoming),
            now,
            np.abs(now),
            dot(face(previous) - face(h[r, k - 2, i]), u),
            dot(x[:, :2] - previous[:, :2], u) / 125,
            norm(rel),
            dot(rel, u),
            v["smoke"][r, k, i, j],
            w[r, k, i, j].any(-1),
            seen[r, k, j, i],
            seen[r, k - 1, i, j],
            seen[r, k - 1, j, i],
            y[:, 5] / 100,
            y[:, 7] / 4500,
            v["flash"][r, k, j] > 0,
        ]

        def clues(age):
            g = k - age
            m = msg[r, step_bin(g), j]
            f = m[:, 1, None] / 32
            pos = h[r, g, i, :3] * (1 - f) + h[r, g - 1, i, :3] * f
            return np.c_[(m[:, 0] > 0) & (norm(pos - m[:, 3:6]) <= m[:, 2]), timing["guns"](j, 32 * age) > 0]

        projected = probe[:, index, :][:, :, [0, 2]].reshape(keep.sum(), -1)
        return np.c_[geo[keep], projected], turned[keep], clues(0)[keep], clues(1)[keep]

    left, yl, sl, pl = candidate(b, 0)
    right, yr, sr, pr = candidate(c, 1)
    np.testing.assert_array_equal(yl, t["switch"][keep])
    assert not (yl & yr).any()
    rows = []
    # Pair is one clock. Ridge predictions target the signed margin
    # (turn to nearer B minus turn to alternative C), including neither.
    # Stacking row orderings forces equivariance when labels are swapped.
    n = len(left)
    y = np.r_[yl * 1.0 - yr, yr * 1.0 - yl]
    delta = left - right
    # Allow movement signatures to have different meaning under
    # flash, smoke, clear lines, and when the observer fired.
    conditions = np.c_[t["flash"][keep], t["smoke"][keep], t["clear"][keep], (timing["guns"](i, 0) > 0)[keep]]
    delta = np.c_[delta, (delta[:, :, None] * conditions[:, None]).reshape(n, -1)]
    geo = np.r_[delta, -delta]
    cue = np.r_[sl * 1.0 - sr, sr * 1.0 - sl]
    lag = np.r_[pl * 1.0 - pr, pr * 1.0 - pl]
    bank = np.c_[np.ones(2 * n), geo, cue, lag]
    base = np.arange(1 + geo.shape[1])
    last = len(base)
    forms = dict(
        base=base,
        actual=np.arange(last + 2),
        lag=np.r_[base, last + 2, last + 3],
        step=np.r_[base, last],
        gun=np.r_[base, last + 1],
    )
    fitted = ridge(d, np.tile(r[keep], 2), bank, (1 + y) / 2, forms)
    prob = {key: p[:n] - p[n:] for key, p in fitted.items()}
    affected = ~t["clear"][keep]
    team = np.arange(10)[None, :] // 5 == i[:, None] // 5
    quiet = (timing["guns"](i, 0) == 0) & (previous[:, 5] == x[:, 5])
    for j in (b, c):
        quiet &= ~seen[r, k, j, i]
        for age in (0, 1, 2):
            quiet &= ~(seen[r, k - age, :, j] & team).any(-1)
    for kind, key in enumerate(("step", "gun")):
        source = sl[:, kind]
        one = source != sr[:, kind]
        if not kind:
            one &= ~sl[:, 1] & ~sr[:, 1] & t["available"][keep]
        sign = 2 * source.astype(float) - 1
        for label, mask in dict(
            affected=affected,
            clear=~affected,
            smoke=t["smoke"][keep],
            flash=t["flash"][keep],
            anchor=affected & (k[keep] == 7),
            fresh=affected & ~pl[:, kind] & ~pr[:, kind],
            no_view=affected & quiet[keep] & ~pl[:, kind] & ~pr[:, kind],
            flash_new=t["fresh"][keep],
            flash_old=t["flash"][keep] & ~t["fresh"][keep],
            farther=affected & ~source,
        ).items():
            sel = mask & one
            if sel.sum() < 50:
                continue
            interval = bootstrap(d, r[keep][sel])
            truth = y[:n][sel] * sign[sel]
            p = prob["actual"][sel] * sign[sel]
            for ref in ("base", "lag", "step" if kind else "gun"):
                alt = prob[ref][sel] * sign[sel]
                u = (truth - alt) ** 2
                z = (truth - p) ** 2
                rows.append(
                    dict(
                        task="margin_" + key,
                        scope=label,
                        model="actual",
                        ref=ref,
                        n=sel.sum(),
                        events=(truth > 0).sum(),
                        other_events=(truth < 0).sum(),
                        rate=truth.mean(),
                        estimate=p.mean(),
                        prior=alt.mean(),
                        base=u.mean(),
                        brier=z.mean(),
                        **interval(u - z),
                    )
                )
            rows.append(
                dict(
                    task="excess_" + key,
                    scope=label,
                    model="observed",
                    ref="base",
                    n=sel.sum(),
                    rate=truth.mean(),
                    prior=(prob["base"][sel] * sign[sel]).mean(),
                    **interval(truth - prob["base"][sel] * sign[sel]),
                )
            )
    return rows


def main():
    d, h = development()[:2]
    t, start, turn, current = subset(d, h)
    death(d, t)
    lines = projections(d, h, t)
    x, pre, post = inputs(t, start, turn, current, lines)
    switch, p1 = score(d, t, x, pre, False)
    dead, p2 = score(d, t, x, post, True)
    pd.DataFrame(switch + dead + redirect(d, t, x, pre, post, lines) + matched(d, h, t) + competitors(d, h, t)).to_csv(
        OUT / "pulsecue.csv", index=False, float_format="%.9g"
    )
    np.savez(
        OUT / "pulsecue-scores-local.npz",
        r=t["r"],
        k=t["k"],
        i=t["i"],
        switch=p1["actual"],
        base=p1["base"],
        death=p2["change"],
        context=p2["actual"],
    )


if __name__ == "__main__":
    main()
