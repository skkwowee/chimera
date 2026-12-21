"""Are the right players moving toward the pressured site?

All preplant development windows. Pressure uses current directed access
of living Ts and a bonus for a known carrier. The projection extrapolates
the past second for 1.5s in the learned assignment or 2s in the fixed
pressure transfer. Per-second speeds are capped by observed displacement. Heading is yaw
toward the approximate radar center. Neither implies a player planned a
push. A cyclic live teammate swap preserves each side's motion summaries
but disconnects each mover from their position, gear, carrier and cues.
Recent emissions and estimated potential sight are not listener receipts.
The latest step in each half second uses its recorded radius against
linearly interpolated positions. Gunfire proximity has no acoustic model.
Series resampling on fixed predictions gives pointwise intervals only.
Sparse/contested, side and timing splits are exploratory. The primary
test scores all snapshots. Round weighting is an evaluation-only check.
The 70s slice gives one forecast per round still sampled preplant then.
Sorted sends the denser CT group to the primary slot independent of
where Ts are, preserving both access totals. Both_sites and both_sorted
also include detailed composition for both sites. This breaks the relation
between teams' route footprints. Opposite applies the original pressure
fit to a CT-only site swap. No swap alters team roster or buy totals.
React uses events overlapping the movement window. Earlier uses the
preceding second, prior to the latest displacement. Neither identifies
a cue as heard or perceived, or provides evidence of intent.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapradar16 import BOUNDS
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def stimuli(h, r):
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r]
    events = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -4:]
    signal = np.zeros((len(r), 4, 10, 3), np.float32)
    for i in range(4):
        a, b = h[r, i - 5, :, :3], h[r, i - 4, :, :3]
        for s in (0, 5):
            j = slice(s, s + 5)
            k = slice(5 - s, 10 - s)
            e = events[:, i, k]
            alpha = e[:, :, None, 1, None] / 32
            pos = alpha * a[:, None, j] + (1 - alpha) * b[:, None, j]
            radius = np.linalg.norm(e[:, :, None, 3:] - pos, axis=-1)
            signal[:, i, j, 0] = ((e[:, :, None, 0] > 0) & (radius <= e[:, :, None, 2])).sum(1)
            dist = np.linalg.norm(b[:, None, j] - b[:, k, None], axis=-1)
            signal[:, i, j, 1] = ((fire[:, i, k, None] > 0) * np.exp(-dist / 1000)).sum(1)
            signal[:, i, j, 2] = sight[:, i, j, k].sum(2)
    own = np.stack([events[..., 0] > 0, fire > 0, np.diff(h[r, -5:, :, 5], axis=1) < 0], axis=3)
    return np.concatenate([signal, own], axis=3)


def centers(d):
    info = json.loads((Path.home() / ".awpy/maps/map-data.json").read_text())
    result = np.zeros((len(d), 2, 2))
    for m, ix in d.groupby("map").indices.items():
        meta = info["de_" + m]
        for j, (x, y, a, b) in enumerate(BOUNDS[m]):
            result[ix, j] = [
                meta["pos_x"] + (x + a) * 0.5 * meta["scale"],
                meta["pos_y"] - (y + b) * 0.5 * meta["scale"],
            ]
    return result


def design(d, h):
    r = np.flatnonzero(h[:, -1, :, 13].max(1) == 0)
    with np.load(OUT / "pressgrid-local.npz") as f:
        dist, live, bomb = [f[k][r] for k in ("dist", "live", "carrier")]
        np.testing.assert_array_equal(f["ages"], [128, 64, 0])
    current = h[r, -1]
    np.testing.assert_array_equal(live, current[:, :, 5] > 0)
    live = live.astype(bool)
    bomb = bomb.astype(bool) & live
    assert not bomb[:, 5:].any() and (bomb.sum(1) <= 1).all()
    idx = np.arange(len(r))
    clock = d.seconds.to_numpy()[r]
    late = (clock / 100) ** 3

    def sides(z):
        return (z * live).reshape(len(r), 2, 5).sum(2)

    count = sides(live)
    assert (count > 0).all()
    hp, armor, gear = current[:, :, 5:8].transpose(2, 0, 1)
    start = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0]
    money = sides(gear)
    base = np.c_[
        clock,
        late,
        (clock >= 95),
        count,
        count.min(1),
        count.prod(1),
        sides(hp),
        sides(armor),
        money,
        sides(gear >= 3500),
        sides(hp <= 35),
        money / count,
        sides(hp) / count,
        sides(start[:, :, 12]),
        sides(start[:, :, 13:16].any(2)),
        start[:, :, 2].reshape(-1, 2, 5).sum(2),
        bomb.any(1),
    ]

    def footprint(at, secondary=False):
        access = np.exp(-at[..., 0] / 900) * live[:, None]
        force = (access[:, :, :5] * (1 + bomb[:, None, :5] * 1.5)).sum(2)
        target = force.argmax(1)
        if secondary:
            target = 1 - target
        near = access[idx, target]
        alt = access[idx, 1 - target]
        carry = (near * bomb).sum(1)
        field = sides(near)
        diff = field[:, 0] - field[:, 1]
        straight = np.exp(-at[idx, target, :, 1] / 900) * live
        pressure = np.c_[
            base,
            field,
            sides(alt),
            sides(straight),
            sides(near**2),
            sides(near * hp),
            sides(near * gear),
            carry,
            (alt * bomb).sum(1),
            field.prod(1),
            carry * diff,
            late * carry,
            late * field[:, 0],
            late * diff,
            near[:, :5].max(1),
            near[:, 5:].max(1),
        ]
        return pressure, target, near, field, diff, carry, alt, straight

    pressure, target, near, field, diff, carry, alt, straight = footprint(dist[:, :, -1])
    path = dist[idx, target]
    route = path[:, -1, :, 0]
    center = centers(d.iloc[r])[idx, target]
    peer = peer_index(live)
    cue = stimuli(h, r)

    def motion(t):
        now = h[r, 2 * t - 5]
        prev = h[r, 2 * t - 7]
        stride = np.linalg.norm(now[:, :, :3] - prev[:, :, :3], axis=2).clip(max=255)
        approach = (path[:, t - 1, :, 0] - path[:, t, :, 0]).clip(-stride, stride)
        yaw = np.deg2rad(now[:, :, 3])
        delta = center[:, None] - now[:, :, :2]
        face = np.cos(np.arctan2(delta[:, :, 1], delta[:, :, 0]) - yaw)
        return approach * live, face * live, stride * live

    speed, face, stride = motion(2)
    old = motion(1)
    now = cue[:, 2:].sum(1)
    prev = cue[:, :2].sum(1)
    team = np.c_[
        pressure, sides(speed), sides(abs(speed)), sides(face), sides(stride), sides(speed * face), sides(old[0])
    ]
    common = np.column_stack([team] + [sides(v) for v in np.moveaxis(now + prev, -1, 0)])

    def swap(v):
        return v[idx[:, None], peer]

    def assignment(m, f, v):
        gain = (np.exp(-np.maximum(0, route - 1.5 * m) / 900) * live) - near
        assert (abs(gain[~live]) == 0).all()
        forward = sides(gain)
        arrival = forward[:, 0] - forward[:, 1]
        b = (gain * bomb).sum(1)
        active = near * (v / 255)
        guard = near * (1 - v / 255) * f
        return np.c_[
            forward,
            sides(gain * gear),
            sides(gain * hp),
            sides(active),
            sides(guard),
            sides(near * f),
            sides(gain * f),
            b,
            (f * bomb * near).sum(1),
            arrival * late,
            b * late,
            arrival * carry,
            arrival * diff,
        ]

    def response(m, f, c):
        # Weight exposures by current access and signed approach.
        return np.column_stack([sides(v * near * signal) for v in np.moveaxis(c, -1, 0) for signal in (m / 255, f)])

    actual = assignment(speed, face, stride)
    wrong = assignment(*map(swap, (speed, face, stride)))
    location = np.column_stack([sides(v * near) for v in np.moveaxis(now, -1, 0)])
    joint = np.c_[common, actual, location]
    # Capacity-matched association control. Preserve all CT access and
    # ordering by CT mass only. This refit cannot read which site CTs
    # hold relative to T pressure. The opposite-site test freezes the fit.
    at = dist[:, :, -1]
    flipped = at.copy()
    flipped[:, :, 5:] = at[:, ::-1, 5:]
    opposite = footprint(flipped)[0]
    dense = near[:, 5:].sum(1) >= alt[:, 5:].sum(1)
    sorted_pressure = np.where(dense[:, None], pressure, opposite)
    # Repeat retaining every CT summary for both sites under either
    # ordering. Remove duplicate route totals and C4 access.
    secondary = footprint(at, True)[0]
    secondary_flip = footprint(flipped, True)[0]

    def both(primary, other):
        return np.c_[primary, np.delete(other[:, base.shape[1] :], [0, 1, 2, 3, 12, 13], axis=1)]

    both_sites = both(pressure, secondary)
    both_sorted = both(sorted_pressure, np.where(dense[:, None], secondary, secondary_flip))
    # CT motion and positions stay fixed while live gear and HP pairing
    # is permuted. Non-CT columns are unchanged.
    wrong_load = pressure.copy()
    for col, v in [(9, hp), (11, gear)]:
        np.testing.assert_allclose(wrong_load[:, base.shape[1] + col], sides(v * near)[:, 1])
        wrong_load[:, base.shape[1] + col] = sides(swap(v) * near)[:, 1]
    models = dict(
        base=base,
        sorted=sorted_pressure,
        both_sites=both_sites,
        both_sorted=both_sorted,
        wrong_load=wrong_load,
        carrier=np.c_[base, carry, (alt * bomb).sum(1), carry * late],
        offense=np.c_[
            base,
            carry,
            (alt * bomb).sum(1),
            carry * late,
            field[:, 0],
            sides(alt)[:, 0],
            sides(straight)[:, 0],
            sides(near**2)[:, 0],
            sides(near * hp)[:, 0],
            sides(near * gear)[:, 0],
            late * field[:, 0],
            near[:, :5].max(1),
        ],
        pressure=pressure,
        motion=team,
        squad=common,
        actual=np.c_[common, actual],
        wrong=np.c_[common, wrong],
        wrong_face=np.c_[common, assignment(speed, swap(face), stride)],
        wrong_move=np.c_[common, assignment(swap(speed), face, swap(stride))],
        reverse=np.c_[common, assignment(-speed, face, stride)],
        lag=np.c_[common, assignment(*old)],
        location=joint,
        react=np.c_[joint, response(speed, face, now)],
        peer=np.c_[joint, response(speed, face, swap(now))],
        earlier=np.c_[joint, response(speed, face, prev)],
        earlier_peer=np.c_[joint, response(speed, face, swap(prev))],
    )

    # A second test freezes the pressure fit. Re-evaluate the same
    # coefficients for both sites with a two-second extrapolation, keeping
    # the clock, equipment and health fixed and averaging 50:50 with now.
    # Unlike a refit, reversed motion cannot learn a compensating sign.
    def flow(t, span):
        cap = span[:, None, :, None]
        return (dist[:, :, t - 1] - dist[:, :, t]).clip(-cap, cap)

    latest = flow(2, stride)
    prior = flow(1, old[2])
    moved = np.take_along_axis(latest, peer[:, None, :, None], axis=2)
    np.testing.assert_allclose(moved.sum(2), latest.sum(2), atol=1e-3)
    damp = now[:, :, :3].sum(2) > 0
    look = (1 + face * np.sign(speed)) * 0.5
    flows = dict(
        project=latest,
        back=-latest,
        other=moved,
        prior=prior,
        aligned=latest * look[:, None, :, None],
        damped=latest * (1 - 0.75 * damp[:, None, :, None]),
        damp_peer=latest * (1 - 0.75 * swap(damp)[:, None, :, None]),
    )
    # Decompose the frozen projection by role and preserve the same
    # recipient slots under each within-side reassignment.
    for name, slots in dict(
        carrier=bomb, attack=live & (np.arange(10) < 5), defense=live & (np.arange(10) >= 5)
    ).items():
        flows["only_" + name] = latest * slots[:, None, :, None]
        flows["swap_" + name] = moved * slots[:, None, :, None]
    fixed = dict(opposite=opposite)
    for name, velocity in flows.items():
        projected = np.maximum(0, dist[:, :, -1] - 2 * velocity)
        projected[..., 0] = np.maximum(projected[..., 0], projected[..., 1])
        fixed[name] = footprint(projected)[0]
    assert all(np.isfinite(x).all() for x in models.values())
    return (
        r,
        models,
        fixed,
        dict(
            all=idx >= 0,
            late=clock >= 70,
            at70=clock == 70,
            sparse=field.min(1) < 0.75,
            no_close_CT=near[:, 5:].max(1) < np.exp(-600 / 900),
            contested=(field.min(1) >= 0.75),
            multi=(count.min(1) >= 2),
            open=clock == 10,
        ),
    )


def score(d, r, y, p, split, rows, subset, mask):
    sample = d.iloc[r[mask]]
    series = pd.factorize(sample.series)[0]
    n = series.max() + 1
    nrounds = sample.groupby(["series", "demo", "round"]).ngroups
    if subset == "at70":
        assert nrounds == len(sample)
    draws = np.random.default_rng(1605).multinomial(n, np.ones(n) / n, size=10000)
    if subset == "round":
        w = 1 / sample.groupby(["series", "demo", "round"]).seconds.transform("size").to_numpy()
    else:
        w = np.ones(len(series))
    den = draws @ np.bincount(series, w)

    def avg(z):
        return w @ z / w.sum()

    loss = {k: (v[mask] - y[mask]) ** 2 for k, v in p.items()}
    pairs = [
        ("pressure", "base"),
        ("carrier", "base"),
        ("offense", "carrier"),
        ("pressure", "offense"),
        ("pressure", "sorted"),
        ("both_sites", "both_sorted"),
        ("both_sites", "pressure"),
        ("pressure", "opposite"),
        ("pressure", "wrong_load"),
        ("earlier", "location"),
        ("earlier", "earlier_peer"),
        ("motion", "pressure"),
        ("squad", "motion"),
        ("actual", "pressure"),
        ("actual", "squad"),
        ("actual", "wrong"),
        ("actual", "wrong_move"),
        ("actual", "wrong_face"),
        ("actual", "reverse"),
        ("actual", "lag"),
        ("location", "actual"),
        ("react", "location"),
        ("react", "peer"),
        ("react", "earlier"),
        ("react", "pressure"),
        ("project", "pressure"),
        ("project", "back"),
        ("project", "other"),
        ("project", "prior"),
        ("aligned", "project"),
        ("damped", "project"),
        ("damped", "damp_peer"),
    ]
    for role in ("carrier", "attack", "defense"):
        pairs.extend([("only_" + role, "pressure"), ("only_" + role, "swap_" + role)])
    # Subgroups are exploratory. Keep the report focused on a few tests.
    if subset not in ("all", "late"):
        pairs = [
            (k, v)
            for k, v in pairs
            if k in ("pressure", "project", "both_sites")
            or (k == "actual" and v in ("pressure", "wrong"))
            or (k.startswith("only_") and v == "pressure")
        ]
    for key, ref in pairs:
        change = loss[ref] - loss[key]
        totals = np.bincount(series, w * change)
        low, high = np.quantile((draws @ totals) / den, [0.025, 0.975])
        omit = (w @ change - totals) / (w.sum() - np.bincount(series, w))
        rows.append(
            dict(
                split=split,
                scope=subset,
                model=key,
                ref=ref,
                n=len(series),
                series=n,
                rounds=nrounds,
                win=avg(y[mask]),
                forecast=avg(p[key][mask]),
                brier=avg(loss[key]),
                baseline=avg(loss[ref]),
                gain=avg(change),
                low=low,
                high=high,
                positive=(totals > 0).sum(),
                omit_min=omit.min(),
                omit_max=omit.max(),
            )
        )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, models, fixed, subsets = design(d, h)
    print("preplant", len(r), {k: v.shape[1] for k, v in models.items()}, flush=True)
    y = d.win.to_numpy(int)[r]
    rows = []
    for split in ("teams", "maps", "extra"):
        use = (r >= n) == (split == "extra")
        pred = {key: np.full(len(r), np.nan) for key in [*models, *fixed]}
        seen = np.zeros(len(r), int)
        for a, b in sets(d, n, r, split):
            seen[b] += 1
            for key, x in models.items():
                sc = StandardScaler()
                train = sc.fit_transform(x[a]).clip(-6, 6)
                test = sc.transform(x[b]).clip(-6, 6)
                # Common penalty, no held-data calibration or fitting of thresholds.
                model = LogisticRegression(C=0.003, max_iter=100, tol=1e-5)
                pred[key][b] = model.fit(train, y[a]).predict_proba(test)[:, 1]
                if key == "pressure":
                    for name, v in fixed.items():
                        predicted = model.predict_proba(sc.transform(v[b]).clip(-6, 6))[:, 1]
                        pred[name][b] = predicted if name == "opposite" else 0.5 * (predicted + pred[key][b])
        np.testing.assert_array_equal(seen, use)
        assert all(np.isfinite(v[use]).all() for v in pred.values())
        for name, mask in dict(**subsets, round=subsets["all"]).items():
            score(d, r, y, pred, split, rows, name, mask & use)
        out = pd.DataFrame(rows)
        print(
            out[(out.split == split) & (out.scope == "all")][
                ["model", "ref", "n", "brier", "gain", "low", "high", "positive"]
            ]
            .round(6)
            .to_string(index=False),
            flush=True,
        )
    out.to_csv(OUT / "pressmove.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
