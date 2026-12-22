"""Augite. Does preserving a just-expired gun report predict a peek?

Exploratory offline development extension of Aegirine. Start at an
impact with a quiet responder lacking a measured enemy screen now
and 16 ticks earlier. A nearby shooting teammate dies within 32 ticks
to the only estimated rival in their view. Keep one row per responder
and fallen teammate. Use +32, +40, +48 from the four-tick checkpoint
at or after death. Both players must still be alive (responder and
killer), round open, all required historical poses available and no
sampled screen of the same rival so far. This is spectator selection,
unsuitable for triggering live advice. Line means first such screen
in the next 32 ticks, estimated using camera, scope, smoke, flash and
walls. Fire means a gunshot within the same horizon. Reply also
requires the first shot after this landmark be strictly after Line.
Trade is personally gun-killing that rival through death +96 or
earlier round end. Win uses the responder side. No claim of actual
perception, intent, targeting, causal effects or communication.

Current uses Aegirine friendly poses, public status, movement and
projection through frozen smoke along the fallen shooter's last
sampled aim. No rival pose or identity enters. Rebuild anonymous
gunfire within 2,000 units in four 8-tick bins at 64 Hz. Exclude self
and suppress bins with any nearby friendly fire. Approximate resultant
azimuth per bin rounded to 30 degrees relative to responder yaw at
the reading. Gun features count active bins in each 16-tick half
and give max alignment to current and 12-tick-prior responder yaw and
the last sampled ally yaw. Exact prior repeats all five features from
eight ticks ago. Check both against the original renderer. Bins 0..4
denote lags 0..7 through 32..39 respectively. Bin 4 uses prior
rounding because it has expired. Silence means absence of a report
under this rule only.

Primary test is Expiry vs Current at +48 for Line. Put back Bin 4
only if no current report remains, with current yaw queries. Expand
always adds Bin 4 to the older half and to the angular maxima. Rotate
turns that extra bin 90 degrees. Counts adds just its occupancy.
Subtract then drops Bin 0 from Expand. Recut shifts the count boundary
by 8 ticks to its prior location. Rebin then uses prior rounding
throughout. Prior finally uses prior yaw queries too. Gaze uses prior
yaw queries on the current four bins. Hold uses Prior unless Bin 0
is active. Geom replaces only the projection block with its earlier
version. Retained combines Geom with Prior. Empty omits all gun inputs.
Each hybrid is refit. Chain contributions are order dependent.

An exploratory follow-up isolates +9 through +16 relative to the
death checkpoint. These are the ticks restored by Expand at +48.
Anchor starts there at every age. Later starts at +17. Pulse restores
the +9 through +16 occupancy only to Later. Shift rotates that bin
90 degrees in Anchor. Mask versions add five nearby-teammate firing
flags that explain bin suppression. This compares direction vs timing
and whether simply having other friendly shooters nearby could explain
the effect. Unmasked and Masked are all-five-bin silence without or
with any suppression. The target windows and cohort differ across ages.

Strict excludes both teams, event and map. Teams allows map, Maps
excludes map alone. Train-fold standardization and Tantalite ridge
logistic penalty 300. Pool fits all three ages with an added linear
clock on overlapping rows from training demos. Equal rescales pooled
nonintercept columns by sqrt(single-age training size / pooled size)
to preserve penalty per training row relative to a single-age fit.
Loose applies the inverse multiplier to single-age inputs, matching
Pool's penalty per row. All target-age rows from held demos stay out
of training. Scores per age, no independent confirmation.

Positive gain equals ref minus model Brier. Series percentile intervals
use 5,000 paired draws at fixed predictions. Weighted divides summed
differences on the indicated subgroup by total landmark size. First
includes all responders to the earliest eligible ally death per round.
Calls use first threshold crossing per round, highest score in ties.
Lead in seconds on hits. Example slots one-based, times relative to
impact in ticks except absolute impact tick.
"""

import numpy as np
import pandas as pd
from aegirineview16 import (
    BLOCKS,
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
from ramsdelliteview16 import affinity, render
from scipy.special import expit

FILE = OUT / "augiteview.csv"


def variants(t, x, bank, guns):
    now = t["when"]
    actor = t["i"]
    ally = pose(bank, t, t["clock"] - 4, t["j"])[:, 3]
    current = x["current"]
    prev = x["previous"]
    key = BLOCKS["sound"]

    def info(at):
        friend, data = render(bank, guns, t, at, actor, False)
        yaw = [pose(bank, t, at - lag, actor)[:, 3] for lag in (0, 12)]
        return (*data["all"], yaw + [ally], friend)

    on, az, head, friend = info(now)
    old, last, back, earlier = info(now - 8)
    np.testing.assert_array_equal(friend[:, 1:], earlier[:, :-1])
    np.testing.assert_array_equal(on[:, 1:], old[:, :-1])

    def describe(active, angle, query=head):
        return np.c_[
            active[:, :2].sum(1),
            active[:, 2:].sum(1),
            np.column_stack([(active * affinity(angle - v[:, None])).max(1) for v in query]),
        ]

    np.testing.assert_allclose(current[:, key], describe(on, az), atol=1e-6)
    np.testing.assert_allclose(prev[:, key], describe(old, last, back), atol=1e-6)
    active = np.c_[on, old[:, -1]]
    bearing = np.c_[az, last[:, -1]]
    expand = describe(active, bearing)
    turn = bearing.copy()
    turn[:, -1] += 90
    cut = active.copy()
    cut[:, 0] = False
    counts = current[:, key].copy()
    counts[:, 1] += old[:, -1]
    expiry = ~on.any(1) & old[:, -1]
    prior = prev[:, key]
    age = np.unique(now - t["clock"]).item()
    slot = (age - 16) // 8
    assert 2 <= slot <= 4
    anchor = active[:, : slot + 1]
    lane = bearing[:, : slot + 1]
    shift = lane.copy()
    shift[:, -1] += 90
    later = describe(anchor[:, :-1], lane[:, :-1])
    pulse = later.copy()
    pulse[:, 1] += anchor[:, -1]
    mask = np.c_[friend, earlier[:, -1]]
    assert not (active & mask).any()
    replacements = dict(
        anchor=describe(anchor, lane),
        later=later,
        pulse=pulse,
        shift=describe(anchor, shift),
        expiry=np.where(expiry[:, None], expand, current[:, key]),
        expand=expand,
        rotate=describe(active, turn),
        counts=counts,
        subtract=describe(cut, bearing),
        recut=describe(old, bearing[:, 1:]),
        rebin=describe(old, last),
        prior=prior,
        gaze=describe(on, az, back),
        hold=np.where(on[:, 0, None], current[:, key], prior),
    )
    forms = dict(current=current, empty=np.delete(current, key, axis=1))
    for name, val in replacements.items():
        forms[name] = current.copy()
        forms[name][:, key] = val
    for k, base in (("geom", "current"), ("retained", "prior")):
        forms[k] = forms[base].copy()
        forms[k][:, BLOCKS["projection"]] = prev[:, BLOCKS["projection"]]
    for k in ("anchor", "pulse", "later", "current"):
        forms["mask_" + k] = np.c_[forms[k], mask]
    flags = dict(
        fresh=on[:, 0],
        recent=~on[:, 0] & on[:, 1:].any(1),
        expired=expiry,
        silent=~active.any(1),
        dropped=old[:, -1],
        overlap=old[:, -1] & on.any(1),
        masked=~active.any(1) & mask.any(1),
        unmasked=~active.any(1) & ~mask.any(1),
    )
    assert (sum(list(flags.values())[:4]) == 1).all()
    t.update(bins=active)
    return forms, flags


def estimate(matrix, truth, group, cv, training, testing, match=None):
    p = np.full_like(truth, np.nan)
    for a, b in cv:
        tr, te = a[group] & training, b[group] & testing
        if not te.any():
            continue
        assert not (a & b).any() and np.isnan(p[te]).all()
        v, z = scale(matrix, tr, te)
        if match is not None:
            factor = np.sqrt((a[group] & match).sum() / tr.sum())
            v[:, 1:] *= factor
            z[:, 1:] *= factor
        p[te] = expit(z @ logits(v, truth[tr], steps=22))
    assert np.isfinite(p[testing]).all()
    return p


def fit(d, panels):
    raw = load()[3]
    guns = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    z = read()
    designs, controls = {}, {}
    for age, (t, _, x) in panels.items():
        designs[age], controls[age] = variants(t, x, history(t, z), guns)
    del z, raw
    rows = []
    times = np.concatenate([np.full(len(t["r"]), age) for age, (t, _, _) in panels.items()])
    r = np.concatenate([t["r"] for t, _, _ in panels.values()])
    truth = np.column_stack([np.concatenate([y[k] for _, y, _ in panels.values()]) for k in KEYS]).astype(float)
    inputs = {k: np.vstack([x[k] for x in designs.values()]) for k in designs[48]}
    group, plan = folds(d, r)
    all_rows = times >= 0
    for split, cv in plan.items():
        print("split", split, len(cv), flush=True)
        pooled = {}
        for k in ("current", "prior", "retained"):
            mat = np.c_[inputs[k], times]
            pooled["pool_" + k] = estimate(mat, truth, group, cv, all_rows, all_rows)
        for age, (t, y, _) in panels.items():
            ids = times == age
            if age == 32 and split != "strict":
                continue
            predictions = {k: v[ids] for k, v in pooled.items()}
            for k, matrix in inputs.items():
                if split != "strict" and k not in (
                    "current",
                    "expiry",
                    "expand",
                    "prior",
                    "retained",
                    "hold",
                    "gaze",
                    "anchor",
                    "later",
                    "pulse",
                    "mask_anchor",
                    "mask_current",
                    "mask_pulse",
                    "empty",
                ):
                    continue
                predictions[k] = estimate(matrix, truth, group, cv, ids, ids)[ids]
                if k in ("current", "retained"):
                    predictions["loose_" + k] = estimate(matrix, truth, group, cv, ids, ids, all_rows)[ids]
                    predictions["equal_" + k] = estimate(np.c_[matrix, times], truth, group, cv, all_rows, ids, ids)[
                        ids
                    ]
            print(
                age,
                split,
                {k: round(float(np.mean((v[:, 0] - y["line"]) ** 2)), 6) for k, v in predictions.items()},
                flush=True,
            )
            report(d, age, t, y, controls[age], split, predictions, rows)
            if split == "strict":
                calls(d, age, t, y, predictions, rows)
    return rows


def report(d, age, t, y, flags, split, p, rows):
    facets = groups(t)
    scopes = dict(all=facets["all"], first=facets["first"], quiet=facets["quiet"], **flags)
    pairs = [(m, "current") for m in p if m != "current"] + [
        ("anchor", "pulse"),
        ("anchor", "shift"),
        ("anchor", "later"),
        ("pulse", "later"),
        ("mask_anchor", "mask_current"),
        ("mask_anchor", "mask_pulse"),
        ("mask_anchor", "mask_later"),
        ("equal_retained", "empty"),
        ("pool_retained", "empty"),
        ("retained", "empty"),
        ("expand", "rotate"),
        ("expand", "counts"),
        ("subtract", "expand"),
        ("recut", "subtract"),
        ("rebin", "recut"),
        ("prior", "rebin"),
        ("prior", "expand"),
        ("prior", "hold"),
        ("prior", "gaze"),
        ("retained", "prior"),
        ("retained", "geom"),
        ("pool_retained", "pool_current"),
        ("pool_prior", "pool_current"),
        ("equal_retained", "equal_current"),
        ("equal_retained", "retained"),
        ("pool_current", "loose_current"),
        ("pool_retained", "loose_retained"),
        ("pool_retained", "retained"),
        ("pool_current", "equal_current"),
        ("pool_retained", "equal_retained"),
        ("loose_retained", "retained"),
    ]
    for scope, mask in scopes.items():
        if split != "strict" and scope != "all":
            continue
        meta = dict(age=age, split=split, scope=scope, n=mask.sum(), rounds=len(np.unique(t["r"][mask])))
        if split == "strict":
            rows.append(dict(kind="counts", **meta, **{k: y[k][mask].sum() for k in KEYS}))
        if mask.sum() < 20:
            continue
        ci = bootstrap(d, t["r"][mask])
        for model, ref in pairs:
            if model not in p or ref not in p:
                continue
            if scope != "all" and (
                ref != "current"
                or model
                not in (
                    "prior",
                    "expiry",
                    "hold",
                    "expand",
                    "gaze",
                    "retained",
                    "equal_retained",
                    "anchor",
                    "mask_anchor",
                )
            ):
                continue
            for j, key in enumerate(KEYS):
                if scope not in ("all", "first", "quiet") and key not in ("line", "win"):
                    continue
                outcome = y[key][mask]
                q = p[model][mask, j]
                loss = (q - outcome) ** 2
                base = (p[ref][mask, j] - outcome) ** 2
                rows.append(
                    dict(
                        kind="score",
                        target=key,
                        model=model,
                        ref=ref,
                        **meta,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=q.mean(),
                        observed=outcome.mean(),
                        weighted=(base - loss).sum() / len(mask),
                        **ci(base - loss),
                    )
                )


def calls(d, age, t, y, p, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for j, k in enumerate(("line", "fire")):
        for model in ("current", "expiry", "anchor", "prior", "retained", "equal_retained", "pool_retained"):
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
    for model in ("expiry", "anchor", "retained", "equal_retained"):
        delta = p[model][:, 0] - p["current"][:, 0]
        q = p[model][:, 0]
        for label, mask in dict(hit=y["line"], trade=y["line"] & y["trade"], miss=~y["line"]).items():
            idx = first(r, clock, q, q >= 0.1)
            idx = idx[mask[idx] & t["bins"][idx].any(1)]
            if model in ("expiry", "anchor"):
                idx = idx[t["bins"][idx, -1] & ~t["bins"][idx, :-1].any(1)]
            if not len(idx):
                continue
            a = idx[np.argmax(delta[idx])]
            ex = d.iloc[r[a]]
            print(
                "example",
                model,
                label,
                ex.pair,
                ex["map"],
                ex["round"],
                int(t["tick"][a]),
                "CT" if t["side"][a] else "T",
                t["j"][a] % 5 + 1,
                t["i"][a] % 5 + 1,
                "on",
                "".join(str(int(v)) for v in t["bins"][a]),
                {k: round(float(p[k][a, 0]), 4) for k in ("current", "expiry", "anchor", "retained", "equal_retained")},
                {k: int(t[k][a]) for k in ("death", "when", "line", "answer", "foe_loss", "loss")},
                {k: int(y[k][a]) for k in KEYS},
                flush=True,
            )


if __name__ == "__main__":
    data, panels = prepare()
    pd.DataFrame(fit(data, panels)).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)
