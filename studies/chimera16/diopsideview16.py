"""Diopside. Does restoring a specific gunfire bearing improve a fixed forecast?

Offline development only, following Augite. Same Aegirine impact cohort
and survival screens at +32, +40 and +48 ticks from the first four-tick
sample on or after an ally's death. At impact a previously quiet
responder had no recent estimated screen. A nearby friendly shooter
had one estimated opponent on screen and fell to them within 32 ticks.
Keep one record per responder and fallen ally. At the landmark require
open round, live responder and killer and no sampled screen of the
killer by this responder. These are spectator selections and labels,
unsuitable for a live trigger. No rival identity or hidden pose as
input. No inference of perception, targeting, intent or causation.

Line is first estimated screen of that rival in the next 32 ticks
accounting for static cover, camera, smoke and flash. Fire is a gunshot
in that window. Reply additionally requires the first post-reading shot
to be strictly after Line. Trade is personally gun-killing the same
rival by death +96 or earlier round end. Win uses responder perspective.

Primary test is Line at +48 comparing Anchor against Muted. Fit the
Augite Anchor model using public status, friendly projection, movement,
and estimated anonymous gunfire from checkpoint +9 to the reading.
Apply the same frozen weights, intercept, centering, scale and clipping
after removing ONLY the +9 through +16 bearing from the three maximum
angular matches. All counts and later reports stay fixed. Muting can
produce unrealistic combinations. Refit trains on those muted inputs.
Injected inserts the bearing in Refit without changing parameters.
Direct is half the sum of Anchor over Muted and Injected over Refit
Brier improvements. Fit is the remainder of Anchor over Refit. These
split input and retraining effects including calibration and slope
changes, not a causal mediation. Omit drops occupancy as well as
the bearing at evaluation only. Current is an ordinary trained
32-tick moving window. Empty trains without gun inputs.

Gun reports are 8-tick bins of resultant azimuth within 2,000 units,
suppressing a bin with any other nearby friendly firing. Rounding to
30 degrees uses facing at +32 for +32, +40 for +40 and +48 in the
restored bin. All fixed perturbations use Anchor parameters. Shift
rotates that bin 90 degrees. Earlier substitutes +1 through +8 when
present, keeping the original otherwise. Other uses the same bin as
estimated from the nearest different living teammate at the rendering
time when available. Substitutions keep the counts unchanged. Donor
averages probabilities over restored bearings of the 24 nearest
same-side emitting responders in training, transferred relative to
each listener's rendering yaw. Match relative ally location and aim,
distance, motion, facing change, projection and later gun reports.
Population uses the same-side active histogram instead. Both preserve
presence. Random_donor scores an individual draw in expectation,
separating perturbation noise from the averaged forecast. Matching
is approximate. Absent cases stay fixed in all bearing tests.

After inspecting timing and other-listener sensitivity, add a common
rendering clock. On cases eligible for Earlier, Reread also uses +32
facing but keeps +9 to +16 emissions. Compare Reread with Earlier to
isolate report timing. Peer_grid rounds the teammate's sector again
relative to the responder. Project the same sector from the teammate's
+12 position to points 256, 512 or 1,024 horizontal units away.
Recompute coarse bearing to each such point from the responder's +12
position. Fan averages the three frozen probabilities. These tests
use friendly position and a hypothetical report exchange only.
The same source need not explain both reports. These transformations
change the bearing only if both listeners have a report. Far and Near
split that set by 500 horizontal units of separation.

An additional audit after Reread compares earlier and later emissions
on common listener-facing and world grids using the end of the restored
bin (+16). Stamp and World replace only its angular contribution for
everyone. Stamp_old and World_old replace it with +1 through +8
when both are present, keeping that grid unchanged. Stamp uses the
listener's facing at +16 as the rounding origin. World uses zero.
Train_stamp and Train_world repeat the exercise with dedicated
refits, also testing omissions under those frozen parameters. Grid
choice is itself informative about the listener's head movement.

Turn averages two binary Briers for signed yaw change beyond five
degrees over the next 16 ticks. Early_turn additionally requires that
interval end strictly before first measured line or post-landmark shot.
Missing, dead or ended counts as neither. Path adds friendly directions,
recent signed turn, later report direction and activity to Anchor.
Magnitude adds cosine of restored direction relative to current facing.
Signed adds sine too. Flip reverses its sine with Signed frozen. Turn
counts compare directions on active cases with absolute sine above 0.1.

Strict excludes both teams, event and map. Teams allows map, Maps
excludes map only. Each age fit separately with Tantalite ridge 300.
Positive gain favors Model over Ref. Intervals use 5,000 whole-series
draws at fixed predictions. Weighted divides subgroup gains by total
landmark size. First includes all responders at first eligible death
per round. Calls take first threshold crossing per round with highest
score in ties. Lead in seconds on hits. Examples give absolute impact
tick then offsets in ticks at 64 Hz, team slots one-based. All tests
exploratory on overlapping development cases.
"""

import numpy as np
import pandas as pd
from aegirineview16 import (
    KEYS,
    OUT,
    bootstrap,
    first,
    folds,
    groups,
    history,
    load,
    logits,
    pose,
    prepare,
    read,
    scale,
)
from augiteview16 import variants as augite_variants
from ramsdelliteview16 import affinity, angle, norm, render, wrap
from scipy.spatial.distance import cdist
from scipy.special import expit

FILE = OUT / "diopsideview.csv"
LABELS = KEYS + ("turn", "early_turn")


def unit(yaw):
    a = np.deg2rad(yaw)
    return np.c_[np.cos(a), np.sin(a)]


def build(t, y, x, bank, guns, age):
    forms, _ = augite_variants(t, x, bank, guns)
    now = t["when"]
    i = t["i"]
    row = np.arange(len(now))
    clock = t["clock"]
    at = clock + min(40, age)
    slot = (min(40, age) - 16) // 8
    live = bank["x"][row, bank["off"].searchsorted(at)]
    actor = pose(bank, t, at, i)
    self_now = pose(bank, t, now, i)
    prior = pose(bank, t, now - 12, i)
    ally = pose(bank, t, clock - 4, t["j"])
    headings = np.column_stack([v[:, 3] for v in (self_now, prior, ally)])
    d = norm(live[:, :, :3] - actor[:, None, :3])
    d[(live[:, :, 5] <= 0) | (np.arange(10)[None, :] // 5 != t["side"][:, None])] = np.inf
    d[row, i] = np.inf
    possible = np.isfinite(d.min(1))
    other = np.where(possible, d.argmin(1), i)
    assert (other // 5 == i // 5).all()

    def sector(time, who, k):
        _, data = render(bank, guns, t, time, who, False)
        active, az = data["all"]
        return active[:, k], az[:, k]

    on, bearing = sector(at, i, slot)
    alternate, alternative = sector(at, other, slot)
    before, early = sector(clock + 32, i, 3)
    prior_on, fixed = sector(clock + 32, i, 2)
    np.testing.assert_array_equal(on, prior_on)
    other_ok = possible & alternate & on
    prior_ok = before & on
    np.testing.assert_array_equal(on, t["bins"][:, (age - 16) // 8])
    bins = np.rint(wrap(bearing - actor[:, 3]) / 30).astype(int) % 12
    pulse = forms["pulse"]

    def restored(az):
        out = pulse.copy()
        out[:, 63:66] = np.maximum(pulse[:, 63:66], on[:, None] * affinity(az[:, None] - headings))
        return out

    anchor = forms["anchor"]
    np.testing.assert_allclose(restored(bearing), anchor, atol=1e-6)
    forms["other"] = restored(np.where(other_ok, alternative, bearing))
    forms["earlier"] = restored(np.where(prior_ok, early, bearing))
    forms["reread"] = restored(np.where(prior_ok, fixed, bearing))

    def peer_grid(theta):
        rounded = actor[:, 3] + 30 * np.rint(wrap(theta - actor[:, 3]) / 30)
        return restored(np.where(other_ok, rounded, bearing))

    forms["peer_grid"] = peer_grid(alternative)
    separation = pose(bank, t, clock + 12, other)[:, :2] - pose(bank, t, clock + 12, i)[:, :2]
    for radius in (256, 512, 1024):
        theta = angle(separation + radius * unit(alternative))
        forms["ray" + str(radius)] = peer_grid(theta)
    t.update(far=other_ok & (norm(separation) >= 500), near=other_ok & (norm(separation) < 500))
    _, stamp = render(bank, guns, t, clock + 16, i, False)
    for k, key in (("stamp", "all"), ("world", "world")):
        available, angles = stamp[key]
        np.testing.assert_array_equal(available[:, 0], on)
        np.testing.assert_array_equal(available[:, 1], before)
        forms[k] = restored(angles[:, 0])
        forms[k + "_old"] = restored(np.where(prior_ok, angles[:, 1], angles[:, 0]))
    replicas = np.stack([restored(actor[:, 3] + 30 * k)[:, 63:66] for k in range(12)], axis=1)
    np.testing.assert_allclose(replicas[row, bins], anchor[:, 63:66], atol=1e-6)
    # Only friendly states and reports later than the restored bin.
    active, az = render(bank, guns, t, now, i, False)[1]["all"]
    recent = active[:, : (age - 16) // 8]
    newest = recent.any(1)
    latest = az[row, recent.argmax(1)]
    motion = self_now[:, :2] - prior[:, :2]
    facing = self_now[:, 3]
    delta = wrap(facing - prior[:, 3])
    offset = ally[:, :3] - self_now[:, :3]
    geom = np.c_[
        unit(angle(offset) - facing),
        unit(ally[:, 3] - facing),
        norm(offset) / 500,
        unit(delta),
        unit(actor[:, 3] - facing),
    ]
    dx = unit(facing)
    displacement = np.c_[(motion * dx).sum(1), motion[:, 1] * dx[:, 0] - motion[:, 0] * dx[:, 1]] / 40
    extras = np.c_[newest, newest[:, None] * unit(latest - facing)]
    match = np.c_[geom, displacement, t["projects"], extras, pulse[:, 63:66]]
    path = np.c_[anchor, match[:, :-3], delta.clip(-60, 60), on]
    rel = unit(bearing - facing) * on[:, None]
    forms.update(
        path=path, mag=np.c_[path, rel[:, 0]], signed=np.c_[path, rel], flip=np.c_[path, rel[:, 0], -rel[:, 1]]
    )
    future = pose(bank, t, now + 16, i)
    valid = (future[:, 5] > 0) & (t["loss"] > now + 16) & (t["remaining"] > now + 16)
    change = np.where(valid, wrap(future[:, 3] - facing), 0)
    clean = (t["answer"] > now + 16) & (t["line"] > now + 16)
    turn = np.c_[change > 5, change < -5]
    truth = np.column_stack([y[k] for k in KEYS] + [turn, turn & clean[:, None]]).astype(float)
    t.update(
        on=on,
        sole=on & ~newest,
        active_other=other_ok,
        active_prior=prior_ok,
        changed=np.any(anchor[:, 63:66] != pulse[:, 63:66], axis=1),
        bins12=bins,
        sine=rel[:, 1],
        change=change,
        clean=clean,
        bearing=wrap(bearing - facing),
    )
    return forms, truth, match, replicas


def neighbours(t, match, tr, te):
    """Weights on the 12 possible angles, using only training donors."""
    ix = np.flatnonzero(te)
    bins = t["bins12"]
    local = np.eye(12)[bins[ix]]
    broad = local.copy()
    for side in (0, 1):
        eligible = t["on"] & (t["side"] == side)
        query = np.flatnonzero(eligible[ix])
        if not len(query):
            continue
        candidates = np.flatnonzero(tr & eligible)
        assert len(candidates) >= 24
        distances = cdist(match[ix[query]], match[candidates], "sqeuclidean")
        selected = candidates[np.argsort(distances, axis=1, kind="stable")[:, :24]]
        local[query] = np.eye(12)[bins[selected]].mean(1)
        broad[query] = np.bincount(bins[candidates], minlength=12) / len(candidates)
    return local, broad


def estimate(t, forms, truth, match, replicas, group, cv):
    specs = {
        "anchor": dict(
            anchor="anchor",
            muted="pulse",
            omit="later",
            shift="shift",
            other="other",
            earlier="earlier",
            reread="reread",
            peer_grid="peer_grid",
            ray256="ray256",
            ray512="ray512",
            ray1024="ray1024",
            stamp="stamp",
            world="world",
            stamp_old="stamp_old",
            world_old="world_old",
        ),
        "pulse": dict(refit="pulse", injected="anchor"),
        "stamp": dict(train_stamp="stamp", stamp_muted="pulse", stamp_early="stamp_old"),
        "world": dict(train_world="world", world_muted="pulse", world_early="world_old"),
        "empty": dict(empty="empty"),
        "current": dict(current="current"),
        "path": dict(path="path"),
        "mag": dict(mag="mag"),
        "signed": dict(signed="signed", flip="flip"),
    }
    p = {k: np.full_like(truth, np.nan) for variants in specs.values() for k in variants}
    for k in ("donor", "population", "variance"):
        p[k] = np.full_like(truth, np.nan)
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (a & b).any() and np.isnan(p["anchor"][te]).all()
        for base, variants in specs.items():
            x = forms[base]
            v, z = scale(x, tr, te)
            beta = logits(v, truth[tr], steps=22)
            mu = x[tr].mean(0)
            sd = x[tr].std(0).clip(0.05)
            for k, test in variants.items():
                w = z
                if test != base:
                    w = np.c_[np.ones(te.sum()), 2 * ((forms[test][te] - mu) / sd).clip(-5, 5)]
                p[k][te] = expit(w @ beta)
            if base != "anchor":
                continue
            choices = 2 * ((replicas[te] - mu[63:66]) / sd[63:66]).clip(-5, 5)
            alt = expit((z @ beta)[:, None, :] + (choices - z[:, None, 64:67]) @ beta[64:67])
            np.testing.assert_allclose(alt[np.arange(te.sum()), t["bins12"][te]], p["anchor"][te], atol=1e-6)
            near, broad = neighbours(t, match, tr, te)
            q = (alt * near[:, :, None]).sum(1)
            p["donor"][te] = q
            p["population"][te] = (alt * broad[:, :, None]).sum(1)
            p["variance"][te] = (near[:, :, None] * (alt - q[:, None, :]) ** 2).sum(1)
    p["fan"] = (p["ray256"] + p["ray512"] + p["ray1024"]) / 3
    assert all(np.isfinite(v).all() for v in p.values())
    for k in ("donor", "population", "muted", "shift", "omit", "other", "earlier", "fan", "peer_grid", "reread"):
        np.testing.assert_allclose(p[k][~t["on"]], p["anchor"][~t["on"]], atol=1e-10)
    return p


def reduce_targets(err):
    return np.c_[err[:, :5], err[:, 5:7].mean(1), err[:, 7:].mean(1)]


def scores(d, age, t, y, truth, p, split, rows):
    variance = p.pop("variance")
    losses = {k: reduce_targets((q - truth) ** 2) for k, q in p.items()}
    losses["random_donor"] = losses["donor"] + reduce_targets(variance)
    direct = 0.5 * (losses["muted"] - losses["anchor"] + losses["refit"] - losses["injected"])
    refit = losses["refit"] - losses["anchor"] - direct
    facets = groups(t)
    scopes = dict(
        all=t["r"] >= 0,
        first=facets["first"],
        quiet=facets["quiet"],
        active=t["on"],
        sole=t["sole"],
        overlap=t["on"] & ~t["sole"],
        absent=~t["on"],
        changed=t["changed"],
        peer=t["active_other"],
        prior=t["active_prior"],
        near=t["near"],
        far=t["far"],
    )
    pairs = [
        ("anchor", k)
        for k in (
            "muted",
            "refit",
            "donor",
            "population",
            "random_donor",
            "earlier",
            "other",
            "shift",
            "omit",
            "empty",
            "current",
        )
    ] + [
        ("injected", "refit"),
        ("muted", "refit"),
        ("donor", "refit"),
        ("anchor", "stamp"),
        ("anchor", "world"),
        ("stamp", "stamp_old"),
        ("world", "world_old"),
        ("train_world", "world_muted"),
        ("train_stamp", "stamp_muted"),
        ("train_world", "world_early"),
        ("train_stamp", "stamp_early"),
        ("train_world", "refit"),
        ("train_stamp", "refit"),
        ("anchor", "train_world"),
        ("anchor", "train_stamp"),
        ("reread", "earlier"),
        ("anchor", "reread"),
        ("peer_grid", "other"),
        ("fan", "peer_grid"),
        ("fan", "other"),
        ("anchor", "peer_grid"),
        ("anchor", "fan"),
        ("anchor", "ray256"),
        ("anchor", "ray512"),
        ("anchor", "ray1024"),
        ("signed", "mag"),
        ("signed", "path"),
        ("signed", "flip"),
        ("signed", "anchor"),
    ]
    print(age, split, {k: round(float(losses[k][:, 0].mean()), 6) for k in losses}, flush=True)
    for scope, m in scopes.items():
        if split != "strict" and scope not in ("all", "sole"):
            continue
        if m.sum() < 20:
            continue
        meta = dict(age=age, scope=scope, split=split, n=m.sum(), rounds=len(np.unique(t["r"][m])))
        ci = bootstrap(d, t["r"][m])
        if split == "strict":
            turn = m & (abs(t["sine"]) > 0.1)
            plus = (t["change"] * t["sine"] > 0) & (abs(t["change"]) > 5) & turn
            minus = (t["change"] * t["sine"] < 0) & (abs(t["change"]) > 5) & turn
            rows.append(
                dict(
                    kind="counts",
                    **meta,
                    **{k: int(y[k][m].sum()) for k in KEYS},
                    active=t["on"][m].sum(),
                    changed=t["changed"][m].sum(),
                    offaxis=turn.sum(),
                    toward=plus.sum(),
                    away=minus.sum(),
                    pre_toward=(plus & t["clean"]).sum(),
                    pre_away=(minus & t["clean"]).sum(),
                )
            )
        for j, key in enumerate(LABELS):
            if scope not in ("all", "first", "sole", "active", "absent") and key not in ("line", "win", "turn"):
                continue
            if scope in ("near", "far", "peer", "prior") and key != "line":
                continue
            for name, diff in dict(direct=direct, fit=refit).items():
                v = diff[m, j]
                rows.append(dict(kind="component", model=name, target=key, **meta, weighted=v.sum() / len(m), **ci(v)))
            for model, ref in pairs:
                if scope in ("peer", "near", "far"):
                    if ref not in ("other", "fan", "peer_grid", "donor"):
                        continue
                elif scope == "prior":
                    if ref not in ("earlier", "reread", "donor"):
                        continue
                elif scope != "all" and not (
                    (model == "anchor" and ref in ("refit", "muted", "donor")) or (model == "signed" and ref == "mag")
                ):
                    continue
                if ("stamp" in model + ref or "world" in model + ref) and key not in ("line", "win"):
                    continue
                if ref in (
                    "ray256",
                    "ray512",
                    "ray1024",
                    "reread",
                    "earlier",
                    "other",
                    "fan",
                    "peer_grid",
                ) and key not in ("line", "fire", "trade", "win"):
                    continue
                if j >= 5 and model != "signed" and ref not in ("muted", "donor", "refit"):
                    continue
                if split != "strict" and ref in ("random_donor", "shift", "omit", "population", "empty", "current"):
                    continue
                loss = losses[model][m, j]
                base = losses[ref][m, j]
                diff = base - loss
                q = reduce_targets(p[model])[m, j]
                other = reduce_targets(p["donor" if ref == "random_donor" else ref])[m, j]
                rows.append(
                    dict(
                        kind="score",
                        target=key,
                        model=model,
                        ref=ref,
                        **meta,
                        score=loss.mean(),
                        base=base.mean(),
                        weighted=diff.sum() / len(m),
                        pred=q.mean(),
                        reference=other.mean(),
                        delta_abs=abs(q - other).mean(),
                        observed=reduce_targets(truth)[m, j].mean(),
                        **ci(diff),
                    )
                )
    if split == "strict":
        alerts(d, age, t, y, p, rows)


def alerts(d, age, t, y, p, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for j, k in enumerate(("line", "fire")):
        for model in ("anchor", "muted", "donor", "signed"):
            q = p[model][:, j]
            for cut in (0.1, 0.15, 0.2, 0.3):
                idx = first(r, clock, q, q >= cut)
                if not len(idx):
                    continue
                hit = idx[y[k][idx]]
                lag = (t["line" if j == 0 else "answer"][hit] - t["when"][hit]) / 64
                rows.append(
                    dict(
                        kind="call",
                        split="strict",
                        age=age,
                        model=model,
                        target=k,
                        n=len(idx),
                        cut=cut,
                        rounds=len(np.unique(r)),
                        pred=q[idx].mean(),
                        observed=len(hit) / len(idx),
                        hits=len(hit),
                        miss=len(idx) - len(hit),
                        lead=np.median(lag) if len(hit) else np.nan,
                        **{goal: y[goal][idx].sum() for goal in KEYS},
                    )
                )
    if age != 48:
        return
    q = p["anchor"][:, 0]
    for label, selection in dict(hit=y["line"], trade=y["line"] & y["trade"], miss=~y["line"]).items():
        idx = first(r, clock, q, q >= 0.15)
        idx = idx[t["on"][idx] & selection[idx]]
        if not len(idx):
            continue
        a = idx[np.argmax(q[idx] - p["donor"][idx, 0])]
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
                k: round(float(p[k][a, 0]), 4)
                for k in ("anchor", "refit", "muted", "donor", "other", "earlier", "fan", "reread")
            },
            {k: int(t[k][a]) for k in ("death", "when", "line", "answer", "foe_loss", "loss", "sole", "change")},
            {k: int(y[k][a]) for k in KEYS},
            flush=True,
        )


def main():
    d, panels = prepare()
    raw = load()[3]
    guns = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    z = read()
    rows = []
    for age, (t, y, x) in panels.items():
        forms, truth, match, replicas = build(t, y, x, history(t, z), guns, age)
        group, plan = folds(d, t["r"])
        for split, cv in plan.items():
            if age == 32 and split != "strict":
                continue
            p = estimate(t, forms, truth, match, replicas, group, cv)
            scores(d, age, t, y, truth, p, split, rows)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
