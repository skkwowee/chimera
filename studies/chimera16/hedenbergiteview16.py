"""Hedenbergite. Freeze anonymous gun sectors before observing later head turns.

Development only. Diopside and Aegirine impact cohort. One responder
per fallen teammate and slot, initially quiet without estimated enemy
screen at impact and 16 ticks earlier. Nearby friendly shooter dies to
the sole rival on their estimated screen within 32 ticks. Zero is the
first four-tick sample at or after death. Keep live respondent, live
killer and open round without measured same-rival screen through +32,
+40 or +48 ticks. These spectator-selected cases cannot trigger live
advice. No rival identity or hidden pose is provided to models.

Line is first estimated same-rival screen in the next 32 ticks under
camera, walls, smoke and flash checks. Fire is a gunshot in that window.
Reply further requires first such shot strictly after Line. Trade is
personally gun-killing that rival by death +96 or earlier round end.
Win uses responder perspective. Turn averages two binary Briers for
signed yaw change above five degrees over 16 ticks. Missing poses,
round end or death count as neither. Turn direction counts restrict
to a latest report off-axis by absolute sine above 0.1. Early counts
require no sampled line or shot during those 16 ticks. These labels
do not prove actual hearing, intent, targeting or causal effects.

Use anonymous gun reports from checkpoint +9 through reading in 8-tick
bins, range 2,000 units, excluding self and suppressing a whole bin
with any nearby teammate firing. Compare anonymous emission directions,
never source tracks. Reproduce the Augite Anchor that quantizes each
bin's resultant at 30 degrees around a later listener yaw. Emit instead
rounds each shot against the listener yaw at its own emission, then
takes the circular mean of these world bearings in the bin. Interpolate
positions and wrapped yaw between neighboring four-tick samples ending
no later than the reading. Held uses the last sample at or before each
shot without interpolation for either position or yaw. World rounds
each shot about a fixed world grid. Degenerate quantized resultants
use the first sector. All retain two occupied-bin counts and maxima
of angular agreement to current facing, facing 12 ticks earlier and
the fallen teammate's last sampled yaw.

Empty has friendly status, movement, public counts and projection,
no anonymous gun input. Pulse adds occupancy only. Head appends signed
turn history and direction to ally and their final gaze to Empty.
Full adds Emit to Head, Count adds Pulse cues. Back rotates all Emit
sectors 90 degrees. Old replaces +9 through +16 by +1 through +8 only
where both reported. Signed adds direction of latest active sector
relative to current facing, with Magnitude retaining cosine only.
Reverse flips sine on evaluation with fixed Signed parameters. These
are controls for heading and timing, not claims of tactical response.

Primary is Emit vs Pulse for Line at +48. A second test sends predicted
Line and Fire to a gun-free win model. Direct fits each target with
Tantalite ridge 300. Stack uses inner four-way series cross-fitting
within each outer training set for the two probabilities, then appends
them to Empty to predict Win. It uses full outer-training forecasts for
held demos. Delta appends changes in these predictions vs Empty only.
Inner folds exclude own series, outer splits carry the generalization
test. Stack and Delta at +48 only. No held outcomes enter any training.

Mix also fits a gun-free win model on training realizations of Line,
Fire and their intersection. Enumerate the four possible states for
each held case and average their conditional predictions under the
forecast probabilities. Bound the separately predicted intersection
by the two marginals' Frechet limits. The conditional model and all
other win inputs are identical across Mix variants. A branch name
indicates the source of the intermediate predictions.

After the sight and fire stages failed to improve Win, repeat with
damage and survival. Hit means gun damage to the same rival after
the reading through ally death +96 or earlier round end. Death means
the responder falls to any cause by then. Impact uses a conditional
mixture and Duel stacks these predictions. Transition summaries
stratify on actual later events for diagnosis only. Their gain is
observed win fraction minus the held Empty win forecast, not a score
improvement. Intervals omitted for strata with fewer than 20 cases.

Strict excludes both teams, event and map, Teams allows map and Maps
excludes map only. Fit separately by age with fold-specific scaling.
Gain is reference minus model Brier with 5,000 series percentile
draws holding predictions fixed. First keeps all responders at the
first eligible death per round. Calls take first threshold crossing
per round and highest prediction on ties. Lead in seconds on hits.
Examples use absolute impact tick then relative ticks at 64 Hz,
one-based slots. All tests exploratory on overlapping development rows.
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
from augiteview16 import variants
from diopsideview16 import unit
from ramsdelliteview16 import affinity, angle, norm, window, wrap
from scipy.special import expit

FILE = OUT / "hedenbergiteview.csv"
LABELS = KEYS + ("turn", "hit", "death")


def emissions(bank, t, guns, age):
    """Reconstruct shot-time listener-relative sectors. Return aggregate bins only."""
    at = t["when"]
    r, e = window(guns, t["r"], t["tick"] + t["clock"], age)
    source = e[:, 2]
    actor = t["i"][r]
    lag = t["tick"][r] + at[r] - e[:, 1]
    event = at[r] - lag
    band = lag // 8
    right = bank["off"].searchsorted(event)
    left = right - 1
    assert (left >= 0).all() and (bank["off"][right] <= at[r]).all()
    prev = right - (bank["off"][right] > event)
    frac = (event - bank["off"][left]) / (bank["off"][right] - bank["off"][left])

    def sample(index):
        listener = bank["x"][r, index, actor, :4].astype(float)
        origin = bank["x"][r, index, source, :3].astype(float)
        return origin - listener[:, :3], listener[:, 3]

    lo, a = sample(left)
    hi, b = sample(right)
    raw = lo * (1 - frac[:, None]) + hi * frac[:, None]
    yaw = a + frac * wrap(b - a)
    same = actor // 5 == source // 5
    size = (len(at), age // 8)

    def reports(delta, facing):
        close = (actor != source) & (norm(delta) <= 2000)
        friendly = close & same
        mask = np.zeros(size, bool)
        mask[r[friendly], band[friendly]] = True

        def total(vectors):
            vec = np.zeros((*size, 2))
            np.add.at(vec, (r[close], band[close]), vectors[close])
            return vec

        direction = delta[:, :2] / norm(delta[:, :2]).clip(0.01)[:, None]
        resultant = total(direction)
        active = (norm(resultant) > 1e-5) & ~mask
        theta = angle(direction)
        first_idx = np.full(size, len(r), int)
        np.minimum.at(first_idx, (r[close], band[close]), np.flatnonzero(close))

        def rounded(head):
            az = head + 30 * np.rint(wrap(theta - head) / 30)
            v = total(unit(az))
            fallback = np.r_[az, 0][first_idx]
            return np.where(norm(v) > 1e-5, angle(v), fallback)

        return active, rounded(facing), rounded(0), angle(resultant)

    on, emit, world, az = reports(raw, yaw)
    held, stale, _, _ = reports(*sample(prev))
    return on, emit, world, az, held, stale


def build(t, y, x, bank, guns, age):
    forms, _ = variants(t, x, bank, guns)
    now = t["when"]
    i = t["i"]

    def actor(lag):
        return pose(bank, t, now - lag, i)

    here = actor(0)
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    heading = here[:, 3]
    past = actor(12)[:, 3]
    probe = (heading, past, ally[:, 3])

    def inputs(mask, bearings):
        return np.c_[
            mask[:, :2].sum(1),
            mask[:, 2:].sum(1),
            np.column_stack([(mask * affinity(bearings - v[:, None])).max(1) for v in probe]),
        ]

    on, emit, world, az, held, stale = emissions(bank, t, guns, age)
    used = on[:, :-1]
    np.testing.assert_array_equal(used, t["bins"][:, : used.shape[1]])
    base = np.repeat(heading[:, None], used.shape[1], axis=1)
    if age == 48:
        base[:, -1] = actor(8)[:, 3]
    recreated = inputs(used, base + 30 * np.rint(wrap(az[:, :-1] - base) / 30))
    np.testing.assert_allclose(recreated, forms["anchor"][:, 61:66], atol=1e-6)
    cues = inputs(used, emit[:, :-1])
    old = emit[:, :-1].copy()
    common = on[:, -1] & on[:, -2]
    old[common, -1] = emit[common, -1]
    empty = forms["empty"]
    delta = wrap(heading - past)
    motion = np.c_[
        delta.clip(-60, 60),
        unit(delta),
        unit(angle(ally[:, :2] - here[:, :2]) - heading),
        unit(ally[:, 3] - heading),
        wrap(heading - actor(4)[:, 3]).clip(-45, 45),
        wrap(actor(4)[:, 3] - actor(8)[:, 3]).clip(-45, 45),
        wrap(actor(8)[:, 3] - actor(16)[:, 3]).clip(-60, 60),
    ]
    head = np.c_[empty, motion]
    full = np.c_[head, cues]
    recent = used.any(1)
    last = emit[np.arange(len(heading)), used.argmax(1)]
    direction = recent[:, None] * unit(last - heading)
    mag = np.c_[full, recent, direction[:, 0]]
    matrices = dict(
        empty=empty,
        pulse=np.c_[empty, cues[:, :2]],
        anchor=forms["anchor"],
        emit=np.c_[empty, cues],
        world=np.c_[empty, inputs(used, world[:, :-1])],
        held=np.c_[empty, inputs(held[:, :-1], stale[:, :-1])],
        head=head,
        count=np.c_[head, cues[:, :2]],
        full=full,
        old=np.c_[head, inputs(used, old)],
        back=np.c_[head, inputs(used, emit[:, :-1] + 90)],
        magnitude=mag,
        signed=np.c_[mag, direction[:, 1]],
        reverse=np.c_[mag, -direction[:, 1]],
    )
    future = actor(-16)
    alive = (future[:, 5] > 0) & (t["loss"] > now + 16) & (t["remaining"] > now + 16)
    change = np.where(alive, wrap(future[:, 3] - heading), 0)
    turn = np.c_[change > 5, change < -5]
    death = ~y["survive"]
    truth = np.column_stack(
        [y[k] for k in KEYS] + [turn, y["line"] & y["fire"], y["hit"], death, y["hit"] & death]
    ).astype(float)
    t.update(
        reported=recent,
        common_report=common,
        change=change,
        sine=direction[:, 1],
        early=(t["answer"] > now + 16) & (t["line"] > now + 16),
        alone=used[:, -1] & ~used[:, :-1].any(1),
        disagree=(abs(recreated[:, 2:] - cues[:, 2:]) > 0.1).any(1),
    )
    return matrices, truth


STAGES = ("empty", "emit", "head", "full", "count")
W = KEYS.index("win")


def fit_stage(x, tr, te, truth):
    v, z = scale(x, tr, te)
    return expit(z @ logits(v, truth[tr], steps=22))


def mixture(prob):
    line = prob[:, 0]
    fire = prob[:, 1]
    both = np.clip(prob[:, -1], np.maximum(line + fire - 1, 0), np.minimum(line, fire))
    p = np.c_[1 - line - fire + both, line - both, fire - both, both]
    assert p.min() >= -1e-10
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-9)
    return p


def fit(d, t, age, truth, matrices, group, cv):
    p = {k: np.full_like(truth, np.nan) for k in matrices}
    stages = {kind + "_" + k: np.full(len(truth), np.nan) for k in STAGES for kind in ("mix", "impact")}
    nested = age == 48
    if nested:
        for name in STAGES:
            stages["stack_" + name] = np.full(len(truth), np.nan)
            stages["duel_" + name] = np.full(len(truth), np.nan)
            if name != "empty":
                stages["delta_" + name] = np.full(len(truth), np.nan)
    series = d.series.to_numpy()[t["r"]]
    blocks = pd.factorize(series)[0] % 4
    scenarios = 5 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    paths = dict(mix=[0, 1, 7], impact=[8, 9, 10])
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p["empty"][te]).all()
        for key, x in matrices.items():
            if key == "reverse":
                continue
            v, z = scale(x, tr, te)
            beta = logits(v, truth[tr], steps=22)
            p[key][te] = expit(z @ beta)
            if key == "signed":
                z[:, -1] = 2 * ((matrices["reverse"][te, -1] - x[tr, -1].mean()) / x[tr, -1].std().clip(0.05)).clip(
                    -5, 5
                )
                p["reverse"][te] = expit(z @ beta)
        v, z = scale(matrices["empty"], tr, te)
        for branch_name, cols in paths.items():
            actual = (truth[tr, cols[0]] + 2 * truth[tr, cols[1]]).astype(int)
            beta = logits(np.c_[v, scenarios[actual]], truth[tr, W, None], steps=22)
            branch = expit((z @ beta[:-3]) + (scenarios @ beta[-3:]).T)
            for name in STAGES:
                stages[branch_name + "_" + name][te] = (mixture(p[name][te][:, cols]) * branch).sum(1)
        if not nested:
            continue
        # Series-level inner folds for stage training. Only folds within tr see labels.
        oof = {k: np.full((len(tr), 4), np.nan) for k in STAGES}
        for fold in range(4):
            left = tr & (blocks != fold)
            right = tr & (blocks == fold)
            if not right.any():
                continue
            assert not np.intersect1d(series[left], series[right]).size
            for key in STAGES:
                oof[key][right] = fit_stage(matrices[key], left, right, truth)[:, [0, 1, 8, 9]]
        for key in STAGES:
            oof[key][te] = p[key][te][:, [0, 1, 8, 9]]
            assert np.isfinite(oof[key][tr | te]).all()

            def stage(inputs, tr=tr, te=te, v=v, z=z):
                v2, z2 = scale(inputs, tr, te)
                coeff = logits(np.c_[v, v2[:, 1:]], truth[tr, W, None], steps=22)
                return expit(np.c_[z, z2[:, 1:]] @ coeff).ravel()

            stages["stack_" + key][te] = stage(oof[key][:, :2])
            stages["duel_" + key][te] = stage(oof[key][:, 2:])
            if key != "empty":
                stages["delta_" + key][te] = stage(oof[key][:, :2] - oof["empty"][:, :2])
    assert all(np.isfinite(q).all() for q in (*p.values(), *stages.values()))
    return p, stages


def summaries(d, t, y, truth, p, stages, age, split, rows):
    losses = {
        k: np.c_[
            (v[:, :5] - truth[:, :5]) ** 2,
            ((v[:, 5:7] - truth[:, 5:7]) ** 2).mean(1),
            (v[:, 8:10] - truth[:, 8:10]) ** 2,
        ]
        for k, v in p.items()
    }
    wins = {k: v[:, W] for k, v in p.items()}
    wins.update(stages)
    cases = groups(t)
    scopes = dict(
        all=t["r"] >= 0,
        first=cases["first"],
        quiet=cases["quiet"],
        active=t["reported"],
        alone=t["alone"],
        both=t["common_report"],
        disagree=t["disagree"],
    )
    direct = [
        ("emit", "pulse"),
        ("emit", "empty"),
        ("emit", "anchor"),
        ("emit", "world"),
        ("emit", "held"),
        ("head", "empty"),
        ("full", "head"),
        ("full", "count"),
        ("full", "emit"),
        ("full", "old"),
        ("full", "back"),
        ("signed", "full"),
        ("signed", "magnitude"),
        ("signed", "reverse"),
    ]
    bridges = [(k, "empty") for k in stages]
    for kind in ("stack", "mix", "delta", "impact", "duel"):
        for name, other in (("emit", "empty"), ("full", "head"), ("full", "count"), ("full", "emit")):
            model, ref = kind + "_" + name, kind + "_" + other
            if model in stages and ref in stages:
                bridges.append((model, ref))
        for k in ("emit", "full"):
            if kind + "_" + k in stages:
                bridges.append((kind + "_" + k, k))

    def brief(a):
        return round(float(a.mean()), 6)

    print(
        age,
        split,
        "line",
        {k: brief(v[:, 0]) for k, v in losses.items()},
        "win",
        {k: brief((q - truth[:, W]) ** 2) for k, q in wins.items()},
        flush=True,
    )
    for scope, m in scopes.items():
        if (split != "strict" and scope != "all") or m.sum() < 25:
            continue
        meta = dict(age=age, split=split, scope=scope, n=m.sum(), rounds=len(np.unique(t["r"][m])))
        ci = bootstrap(d, t["r"][m])
        if split == "strict":
            used = m & (abs(t["sine"]) > 0.1)
            turned = used & (abs(t["change"]) > 5)
            toward = turned & (t["sine"] * t["change"] > 0)
            away = turned & ~toward
            rows.append(
                dict(
                    kind="counts",
                    **meta,
                    **{k: y[k][m].sum() for k in KEYS},
                    offaxis=used.sum(),
                    toward=toward.sum(),
                    away=away.sum(),
                    before_toward=(toward & t["early"]).sum(),
                    before_away=(away & t["early"]).sum(),
                )
            )
        for model, ref in direct:
            if scope != "all" and (model, ref) not in (
                ("emit", "pulse"),
                ("full", "count"),
                ("signed", "magnitude"),
                ("full", "old"),
            ):
                continue
            for j, k in enumerate(LABELS):
                if scope not in ("all", "first", "quiet") and k not in ("line", "fire", "turn"):
                    continue
                loss = losses[model][m, j]
                base = losses[ref][m, j]
                rows.append(
                    dict(
                        kind="direct",
                        **meta,
                        model=model,
                        ref=ref,
                        target=k,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, j + (2 if j > 5 else 0)].mean() if j != 5 else np.nan,
                        observed=truth[m, j + (2 if j > 5 else 0)].mean() if j != 5 else np.nan,
                        **ci(base - loss),
                    )
                )
        for model, ref in bridges:
            if scope != "all" and not (
                scope in ("first", "quiet") and ref == "empty" and model.endswith(("_full", "_emit"))
            ):
                continue
            loss = (wins[model][m] - truth[m, W]) ** 2
            base = (wins[ref][m] - truth[m, W]) ** 2
            rows.append(
                dict(
                    kind="win",
                    **meta,
                    target="win",
                    model=model,
                    ref=ref,
                    score=loss.mean(),
                    base=base.mean(),
                    pred=wins[model][m].mean(),
                    observed=truth[m, W].mean(),
                    shift=abs(wins[model][m] - wins[ref][m]).mean(),
                    **ci(base - loss),
                )
            )
    if split == "strict":
        for name, cols in dict(sight_fire=(0, 1), hit_death=(8, 9)).items():
            for a in (0, 1):
                for b in (0, 1):
                    m = (truth[:, cols[0]] == a) & (truth[:, cols[1]] == b)
                    if not m.any():
                        continue
                    err = truth[m, W] - wins["empty"][m]
                    ci = bootstrap(d, t["r"][m])(err) if m.sum() >= 20 else dict(gain=err.mean())
                    rows.append(
                        dict(
                            kind="transition",
                            age=age,
                            split=split,
                            target=name,
                            left=a,
                            right=b,
                            n=m.sum(),
                            rounds=len(np.unique(t["r"][m])),
                            observed=truth[m, W].mean(),
                            pred=wins["empty"][m].mean(),
                            trade=y["trade"][m].sum(),
                            **ci,
                        )
                    )
        alerts(d, t, y, p, wins, age, rows)


def alerts(d, t, y, p, wins, age, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for j, k in enumerate(("line", "fire")):
        for model in ("empty", "anchor", "emit", "full", "signed"):
            q = p[model][:, j]
            for cut in (0.1, 0.15, 0.2, 0.3, 0.4):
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
    q = p["emit"][:, 0]
    for label, selection in dict(hit=y["line"], trade=y["line"] & y["trade"], miss=~y["line"]).items():
        idx = first(r, clock, q, q >= 0.15)
        idx = idx[t["reported"][idx] & selection[idx]]
        if not len(idx):
            continue
        a = idx[np.argmax(q[idx] - p["pulse"][idx, 0])]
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
            {k: round(float(p[k][a, 0]), 4) for k in ("empty", "pulse", "emit", "full")},
            "win",
            {k: round(float(wins[k][a]), 4) for k in ("empty", "emit", "stack_emit", "mix_emit")},
            {k: int(t[k][a]) for k in ("death", "when", "line", "answer", "foe_loss", "loss", "change")},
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
        matrices, truth = build(t, y, x, history(t, z), guns, age)
        group, plan = folds(d, t["r"])
        for split, cv in plan.items():
            if age != 48 and split != "strict":
                continue
            p, stages = fit(d, t, age, truth, matrices, group, cv)
            summaries(d, t, y, truth, p, stages, age, split, rows)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
