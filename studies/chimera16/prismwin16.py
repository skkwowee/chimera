"""Stress-test the post hoc tactical hybrid on frozen development forecasts.

Reuse focalaudit without retraining. Phase is the phasepatch baseline.
Equipment adds the freeze-loadout difference alone. History adds the
prefix difference alone. The candidate uses both in their original order,
with clipping after each step. Retained is a separate earlier model.
Only map- and team-held core forecasts have these baseline predictions.
Strict and extra use wide. Maps and teams score the same rounds.

The hybrid uses half of the full tactical logit difference on preplant
static-ray clocks and half of the opening kill direction difference on
the other preplant clocks. No endpoint or postplant adjustment is made.
Persistent means at least one live opposing pair has a static ray both
now and one half-second earlier. The ray need not be clear of smoke
or in either player's field of view. Fresh clocks have current rays
and no persistent pair. The new mask flags any currently open pair
that was closed, so new and persistent can overlap. Toward means the update points
back toward wide from the frozen anchor. Boost uses a slope of .75
when persistent OR toward, .50 elsewhere. On wide itself, toward never
fires. Restrained starts at .25 for fresh or .50 otherwise, then adds
.25 for toward. Equal RMS is a retrospective strength control scaled
on an unlabeled full held cohort. No map identity or observed outcome selects a correction.

Audit the weak map and phase groups using initial, unmodified clock
weights normalized within the full reference cohort. For each diagnostic
group, gain is the contribution to the whole cohort or the whole weak
map. The preplant clock partitions overlap. Low equipment means at
least one team starts below $3000 of mean gear value at freeze end.
Early is before +40s and late starts at +70s. Large probability moves
are strictly above three points. Conditional gain divides that by the group's weight. For a shift
d = q - p, contribution = E[2(y-p)d] - E[d^2]. The first term is the
local direction and the second the exact quadratic cost. Bias is mean
predicted T win minus win rate. Calibration in deciles is descriptive.
In a cohort, bin_linear is the direction term explained by changes to
the mean error within each initial probability decile, within_linear
is the remaining within-decile association. bias_linear uses one global
bin instead. These reuse labels for diagnosis only. The sensitivity
without the Overpass series omits both whole series on all maps.

Changes were explored on these same data. Include a common series sign
flip across all piloted candidate changes on maps and teams, using the
maximum absolute standardized gain against the hybrid. This symmetry
diagnostic cannot cover previous choices, shared training or matchups.
Fixed held predictions throughout. No validation or confirmation data.
"""

import numpy as np
import pandas as pd
from braidblend16 import path
from finalaudit16 import losses, metrics
from focalangle16 import predictions
from focaltransfer16 import contributions, layout
from gaplift16 import references
from history16 import OUT, development
from order16 import weights
from pressmatch16 import compare
from scipy.optimize import brentq
from scipy.special import expit, logit
from strandgrid16 import grid


def inputs(split, d, g):
    z, models = predictions(split)
    r = z["r"]
    with np.load(path(split)) as f:
        use = f["use"]
        wide = f["wide"][use]
    frame = d.iloc[use].reset_index(drop=True)
    y = frame.win.to_numpy()
    w = weights(frame)
    ix = np.searchsorted(np.flatnonzero(use), r)
    np.testing.assert_array_equal(np.flatnonzero(use & ~g["post"]), r)
    np.testing.assert_allclose(wide[ix], z["wide"])
    phases = layout(g, r)
    first, _, full, changes = contributions(z, models)
    move = full - changes["support"].sum(1)

    def fill(v):
        p = np.zeros(len(y), dtype=v.dtype)
        p[ix] = v
        return p

    ray = fill(phases["ray"].any(1))
    raw = fill(logit(full) - logit(z["wide"]))
    direction = fill(logit(full) - logit(move))
    hybrid = np.where(ray, raw, direction)
    anchors = dict(wide=wide)
    if split in ("maps", "teams"):
        anchors.update(references(split, y, w))
        phase = np.load(OUT / f"phasepatch-{split}-local.npz")["combined"]
        with np.load(OUT / f"freezescore-{split}-local.npz") as bank:
            buy = 0.5 * (bank["freeze_weapons"] - bank["both"])
        decay = np.load(OUT / f"prefixfit-{split}-local.npz")["decay"]
        early = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        opening = 0.5 * (decay - early)
        fit = (phase + buy).clip(0, 1)
        np.testing.assert_allclose((fit + opening).clip(0, 1), anchors["candidate"])
        anchors.update(phase=phase, equipment=fit, history=(phase + opening).clip(0, 1))
    live = g["live"][use]
    count = live.reshape(-1, 2, 5).sum(2)
    frozen = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[use, 0, :, 2].reshape(-1, 2, 5).mean(2)
    facts = dict(
        ray=ray,
        pre=~g["post"][use],
        count=count,
        frozen=frozen,
        time=frame.seconds.to_numpy(),
        sight=fill(phases["sight"].any(1)),
        raw=raw,
        direction=direction,
        rate=fill(first.sum(1)),
        hybrid=hybrid,
        pistol=frame["round"].isin([1, 13]).to_numpy(),
        new=fill(phases["new"].any(1)),
        held=fill(phases["held"].any(1)),
    )
    return frame, y, w, anchors, facts


def apply(p, shift):
    good = (p > 0) & (p < 1) & (shift != 0)
    q = p.copy()
    q[good] = expit(logit(p[good]) + shift[good])
    return q


def proposals(p, z, wide, w):
    # All scales and masks tested in exploration, including those
    # discarded. Base predictions are never tuned to a held outcome.
    ray = z["ray"]
    held = z["held"]
    t = z["time"]
    a = 0.5 * z["hybrid"]
    direction = 0.5 * z["direction"]
    rest = 0.5 * z["raw"] - direction
    toward = (p - wide) * a < 0
    away = (p - wide) * a > 0
    assert np.all(~held | ray)
    align = z["raw"] * direction > 0
    firm = (p - 0.5) * a > 0
    edge = held | toward
    scales = dict(
        hybrid=a,
        ray=a * ray,
        quarter=0.5 * a,
        three_quarters=1.5 * a,
        full=2 * a,
        persistent=a * (1 + 0.5 * held),
        fresh=a * (1 + 0.5 * (ray & ~held)),
        new=a * (1 + 0.5 * z["new"]),
        hidden=a * (1 + 0.5 * ~ray),
        exposed=a * (1 + 0.5 * ray),
        persistent_full=a * (1 + held),
        not_fresh=a * (1 + 0.5 * (held | ~ray)),
        trust=a * (0.5 + held + 0.5 * ~ray),
        toward=a * (1 + 0.5 * toward),
        not_away=a * (1 + 0.5 * ~away),
        away=a * (1 + 0.5 * away),
        discount=a * (1 - 0.5 * away),
        boost=a * (1 + 0.5 * edge),
        inverse=a * (1 + 0.5 * ~edge),
        votes=a * (0.5 + 0.5 * held + 0.5 * toward),
        restrained=a * (0.5 + 0.5 * held + 0.5 * ~ray + 0.5 * toward),
        aligned=a * (0.5 + 0.5 * held + 0.5 * align),
        traced=a * (0.5 + 0.5 * held + 0.5 * ~ray + 0.5 * align),
        confirm=a * (0.5 + align),
        support=a * (1 + 0.5 * align),
        rest=a * (0.5 + (rest * direction > 0)),
        slow=a * (1 + 0.5 * (z["rate"] <= 0.5)),
        fast=a * (1 + 0.5 * (z["rate"] > 0.5)),
        early=a * (1 + 0.5 * (t < 40)),
        late=a * (1 + 0.5 * (t >= 70)),
        close=a * (1 + 0.5 * (abs(p - 0.5) < 0.1)),
        confident=a * (1 + 0.5 * (abs(p - 0.5) > 0.3)),
        yes_sight=a * (1 + 0.5 * z["sight"]),
        no_sight=a * (1 + 0.5 * ~z["sight"]),
        against_t=a * (1 + 0.5 * (p < 0.5)),
        depleted=a * (1 + 0.5 * (z["count"].min(1) < 5)),
        sharpen=a * (1 + 0.5 * firm),
        soften=a * (1 - 0.5 * firm),
        protect=direction + ray * rest * (0.5 + 0.5 * held),
        damp=direction + ray * rest * (0.5 + held),
        more=direction * (1 + 0.5 * ~ray) + ray * rest * (0.5 + held),
    )
    bank = {k: apply(p, v) for k, v in scales.items()}
    for size in [2, 3, 5]:
        bank[f"cap{size}"] = p + (bank["hybrid"] - p).clip(-size / 100, size / 100)
    # Intensity control: same RMS probability shift, one slope across
    # all phases. Computed solely from predictor outputs and weights.
    target = w @ ((bank["boost"] - p) ** 2)

    def diff(s):
        return w @ ((apply(p, s * a) - p) ** 2) - target

    matched = brentq(diff, 0.0, 2.0)
    bank["equal_rms"] = apply(p, matched * a)
    np.testing.assert_allclose(w @ ((bank["equal_rms"] - p) ** 2), target, atol=1e-10)
    fixed = ~z["pre"] | (p == 0) | (p == 1)
    for v in bank.values():
        np.testing.assert_array_equal(v[fixed], p[fixed])
    return bank, matched * 0.5


def sensitivity(f, y, w, p, q):
    delta = q - p
    linear = 2 * (y - p) * delta
    loss = delta**2
    gain = linear - loss
    np.testing.assert_allclose(gain, (p - y) ** 2 - (q - y) ** 2, atol=1e-12)
    rounds = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rd = np.bincount(rounds, w * gain)
    mass = np.bincount(rounds, w)
    by_map = f.groupby("map").ngroup().to_numpy()
    map_gain = np.bincount(by_map, w * gain) / np.bincount(by_map, w)

    def deleted(order):
        return (rd.sum() - rd[order].sum()) / (1 - mass[order].sum())

    a = metrics((losses(p, y) * w[:, None]).sum(0))
    b = metrics((losses(q, y) * w[:, None]).sum(0))
    bins = np.minimum((p * 10).astype(int), 9)
    m = np.bincount(bins, w)
    err = np.bincount(bins, w * (y - p)) / m.clip(min=1.0e-18)
    between = 2 * w @ (err[bins] * delta)
    bias_linear = 2 * (w @ (y - p)) * (w @ delta)
    return dict(
        linear=w @ linear,
        cost=w @ loss,
        shift=w @ abs(delta),
        bias_linear=bias_linear,
        bin_linear=between,
        within_linear=w @ linear - between,
        drop_best1=deleted([rd.argmax()]),
        drop_worst1=deleted([rd.argmin()]),
        old_bias=a[3],
        bias=b[3],
        old_ece=a[2],
        ece=b[2],
        log_gain=a[1] - b[1],
        worst_map=map_gain.min(),
        drop_best5=deleted(np.argsort(-rd)[:5]),
        drop_worst5=deleted(np.argsort(rd)[:5]),
        rounds_up=(rd > 1e-12).sum(),
        rounds_down=(rd < -1e-12).sum(),
    )


def groups(f, z, p, q, wide):
    pre = z["pre"]
    ray = z["ray"]
    opening = z["count"].min(1) == 5
    delta = q - p
    large = abs(delta) > 0.03
    firm = abs(q - 0.5) > abs(p - 0.5)
    toward = (p - wide) * delta < 0
    cheap = z["frozen"].min(1) < 3000
    t = z["time"]
    fresh = ray & ~z["held"]
    return dict(
        all=pre | ~pre,
        pre=pre,
        ray=ray,
        hidden=pre & ~ray,
        seen=z["sight"],
        ray_unseen=ray & ~z["sight"],
        persistent=z["held"],
        fresh=fresh,
        fresh_low_equip=fresh & cheap,
        fresh_full_equip=fresh & ~cheap,
        fresh_large=fresh & large,
        fresh_small=fresh & ~large,
        fresh_sharp=fresh & firm,
        fresh_soft=fresh & ~firm,
        fresh_seen=fresh & z["sight"],
        fresh_toward=fresh & toward,
        fresh_non_toward=fresh & ~toward,
        fresh_favors_t=fresh & (delta > 0),
        fresh_favors_ct=fresh & (delta < 0),
        early=pre & (t < 40),
        middle=pre & (t >= 40) & (t < 70),
        late=pre & (t >= 70),
        five_each=pre & opening,
        depleted=pre & ~opening,
        low_equip=pre & cheap,
        full_equip=pre & ~cheap,
        pistol=pre & z["pistol"],
        toward=pre & toward,
        non_toward=pre & ~toward,
        sharp=pre & firm,
        soft=pre & ~firm,
        favors_t=delta > 0,
        favors_ct=delta < 0,
        large=large,
        large_ray=large & ray,
        other=pre & ~(large & ray),
        first=pre & (t == f.groupby(["series", "demo", "round"]).seconds.transform("min").to_numpy()),
    )


def slice_rows(split, f, y, w, z, p, q, wide):
    options = groups(f, z, p, q, wide)
    maps = f["map"].to_numpy()
    rows = []
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = f.series.to_numpy()
    for scope in ("all", "overpass"):
        take = maps == scope if scope != "all" else np.ones(len(maps), dtype=bool)
        if not take.any():
            continue
        denom = w[take].sum()
        sets = options.copy()
        if scope == "all":
            sets.update({"map_" + k: maps == k for k in np.unique(maps)})
        else:
            sets.update({f"series_{s}": series == s for s in np.unique(series[take])})
        for key, m in sets.items():
            mask = m & take
            if not mask.any():
                continue
            x = w[mask] / denom
            d = q[mask] - p[mask]
            residual = y[mask] - p[mask]
            linear = 2 * x @ (residual * d)
            cost = x @ (d * d)
            weight = x.sum()
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    ref="base",
                    model="hybrid",
                    segment=key,
                    n=mask.sum(),
                    series_n=np.unique(series[mask]).size,
                    rounds=np.unique(rd[mask]).size,
                    weight=weight,
                    linear=linear,
                    cost=cost,
                    gain=linear - cost,
                    conditional=(linear - cost) / weight,
                    base=x @ (residual**2) / weight,
                    brier=x @ ((residual - d) ** 2) / weight,
                    old_bias=-(x @ residual) / weight,
                    bias=x @ (d - residual) / weight,
                    shift=x @ abs(d) / weight,
                )
            )
    return rows


def audit(rows, checks, effects, split, d, g):
    f, y, w, anchors, z = inputs(split, d, g)
    principal = "candidate" if "candidate" in anchors else "wide"
    weak = f["map"].eq("overpass").to_numpy()
    for label, p in anchors.items():
        bank, slope = proposals(p, z, anchors["wide"], w)
        primary = label == principal
        hybrid = bank["hybrid"]
        if primary:
            for record in slice_rows(split, f, y, w, z, p, hybrid, anchors["wide"]):
                rows.append(dict(kind="partition", anchor=label, **record))
        if label == "candidate":
            order = pd.factorize(f.series, sort=True)[0]
            assert len(np.unique(order)) == 16
            for k, b in bank.items():
                if k == "hybrid":
                    continue
                value = (hybrid - y) ** 2 - (b - y) ** 2
                effects[split, k] = pd.Series(np.bincount(order, w * value), index=np.unique(f.series))
        bank["base"] = p
        pairs = [("base", "hybrid"), ("base", "boost"), ("hybrid", "boost")]
        if primary:
            controls = (
                "quarter",
                "three_quarters",
                "full",
                "toward",
                "persistent",
                "fresh",
                "cap2",
                "cap3",
                "cap5",
                "restrained",
                "equal_rms",
                "inverse",
                "ray",
            )
            pairs += [("base", k) for k in controls]
            pairs += [(k, "boost") for k in ("three_quarters", "toward", "persistent", "equal_rms", "inverse")]
        if label == "candidate":
            pairs += [("hybrid", k) for k in bank if k not in ("hybrid", "base", "boost")]
        for ref, k in pairs:
            a, b = bank[ref], bank[k]
            stats = compare(f, y, a, b, w)
            extra = sensitivity(f, y, w, a, b) if primary else {}
            if weak.any():
                extra.update(overpass_gain=np.average(((a - y) ** 2 - (b - y) ** 2)[weak], weights=w[weak]))
            if ref == "base" and k == "hybrid" and primary:
                keep = checks[(checks.split == split) & (checks.ref == "base") & (checks.model == "hybrid")].iloc[0]
                np.testing.assert_allclose(
                    [stats["gain"], stats["brier"], extra.get("worst_map")],
                    [keep.gain, keep.brier, keep.worst_map],
                    atol=1.0e-11,
                    rtol=0,
                )
            rows.append(
                dict(
                    kind="cohort",
                    split=split,
                    anchor=label,
                    ref=ref,
                    model=k,
                    scope="all",
                    segment="all",
                    scale=slope if k == "equal_rms" else np.nan,
                    **stats,
                    **extra,
                )
            )
            if weak.any() and ref == "base" and k in ("hybrid", "boost"):
                fr = f[weak].reset_index(drop=True)
                ww = w[weak] / w[weak].sum()
                stats = sensitivity(fr, y[weak], ww, a[weak], b[weak])
                rows.append(
                    dict(
                        kind="cohort",
                        split=split,
                        anchor=label,
                        ref=ref,
                        model=k,
                        n=len(fr),
                        scope="overpass",
                        segment="all",
                        base=ww @ ((a[weak] - y[weak]) ** 2),
                        brier=ww @ ((b[weak] - y[weak]) ** 2),
                        gain=stats["linear"] - stats["cost"],
                        **stats,
                    )
                )
        if label == "candidate":
            other = ~f.series.isin(f.loc[weak, "series"]).to_numpy()
            fr = f[other].reset_index(drop=True)
            ww = w[other] / w[other].sum()
            np.testing.assert_allclose(ww, weights(fr))
            assert fr.series.nunique() == 14
            for ref, k in (("base", "hybrid"), ("base", "boost"), ("hybrid", "boost")):
                aa, bb = bank[ref][other], bank[k][other]
                rows.append(
                    dict(
                        kind="cohort",
                        split=split,
                        anchor=label,
                        ref=ref,
                        model=k,
                        scope="without_overpass_series",
                        segment="all",
                        **compare(fr, y[other], aa, bb, ww),
                        **sensitivity(fr, y[other], ww, aa, bb),
                    )
                )
    print(split, len(rows), flush=True)


def multiple(tab, effects):
    keys = list(effects)
    assert all(effects[k].index.equals(effects[keys[0]].index) for k in keys)
    x = np.stack([effects[k].to_numpy() for k in keys])
    scale = np.sqrt((x * x).sum(1)).clip(min=1.0e-18)
    signs = 1.0 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    scores = abs((signs @ x.T) / scale)
    observed = scores[0]
    maximum = scores.max(1)
    for i, (split, model) in enumerate(keys):
        mask = (
            (tab.scope == "all")
            & (tab.anchor == "candidate")
            & (tab.split == split)
            & (tab.ref == "hybrid")
            & (tab.model == model)
        )
        assert mask.sum() == 1
        tab.loc[mask, "tests"] = len(keys)
        tab.loc[mask, "sign_p"] = (scores[:, i] >= observed[i] - 1.0e-10).mean()
        tab.loc[mask, "max_p"] = (maximum >= observed[i] - 1.0e-10).mean()
    return tab


def main():
    d = development()[0]
    g = grid()
    checks = pd.read_csv(OUT / "focalaudit.csv")
    rows = []
    effects = {}
    for split in ("maps", "teams", "strict", "extra"):
        audit(rows, checks, effects, split, d, g)
    tab = multiple(pd.DataFrame(rows), effects)
    tab.to_csv(OUT / "prismwin.csv", index=False, float_format="%.11f")
    keep = tab.query("kind=='cohort' and scope=='all' and ref=='hybrid' and model=='boost'")
    print(
        keep[
            [
                "split",
                "anchor",
                "base",
                "brier",
                "gain",
                "series_low",
                "series_high",
                "overpass_gain",
                "sign_p",
                "max_p",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
