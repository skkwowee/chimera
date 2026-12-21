"""Balsa. Does a screened pair have the first fight one to three seconds out?

Use Teak's development-only preplant unordered pair-clocks, one active
detonation crossing at least one eligible potential view. Primary fixed
before scoring. First positive opposing gun damage on this pair must be
in ticks 64..192 and strictly before all other opposing firearm damage.
Short rounds, early hits and ties with any different pair are retained.
Equal weight per pair-clock. Teak's Build with strongest competing lines
(near, aim, readiness, visibility and recent cues) versus the same model
with smoke age 18..<20 and >=20 indicators. These bands came from Teak.
Each held refit uses C=.1 standardized logistic regression trained on
its own training rows. Strict excludes event, teams and map. Panels
overlap. Positive gains reduce Brier. Intervals resample whole series at
fixed forecasts. Ten-bin ECE includes all eligible forecasts.

Early moves both bands five seconds earlier. Wrong uses the nearest
alternative active smoke to pair midpoint or zero if absent. Plain omits
the extra competition terms. Moving projects both poses one and two
recent increments, each capped at 125 units. Back reverses that motion.
Small is an exploratory compact model added after seeing overconfidence.
Quiet excludes fire from either actor in the last 128 ticks. At most one
alert per round, strongest pair at first eligible clock above or equal
to 20%. Teak alerts compare the prior any-hit model at 50%. Volume50 uses
the panel's 50th largest round maximum as retrospective threshold only.

Retrospective audit uses separate damage and kill events. Aligned first
hits require unambiguous direction, one damaging gun pair on that tick
and matching damage. At_hit crosses the original fixed ellipsoid despite
possible expiry. Moved_only means geometry cleared without observed
expiry by impact. Shooter-only and target-only endpoint tests overlap.
No expiry event before round end does not establish continued visibility
obstruction. Kill flags require one gun death on the kill tick. The pair
kill can follow the first hit or reverse its direction. First restricts
flags to an immediately lethal hit. Flag age is at the actual kill, and
flag_gap contrasts <20 with 21..<22 seconds after the original detonation.
Interior uses normalized gap <=.75. Observed_end requires expiry observed
by round end. These descriptive bands were examined after scoring. The
engine thrusmoke flag can refer to any smoke. Neither it nor an eye-to-
torso segment identifies rendered visibility, intent or causal effects.

Run positional arguments 0 and 1 sequentially to build the anonymous
event archive from local development demos after Teak. Then run without
arguments. The local result aligns with teakcue-local.npz. Only band,
small_band and alert are forecasts. All other outcomes are reveal-only.
"""

import sys

import numpy as np
import pandas as pd
from history16 import OUT
from islegrid16 import SPLITS
from teakcue16 import design, predict, read, select, stats

PATH = OUT / "balsacue-events-local.npz"


def tape():
    with np.load(OUT / "teakcue-local.npz") as f:
        return dict(f)


def names(t):
    return np.array([f"{s}_{d}" for s, d in zip(t["series"], t["demo"], strict=True)])


def extract(part):
    """Retrospective only. Save anonymous event-level poses and game flags."""
    from fireclock16 import GUNS, DemoParser, sources

    t = tape()
    demo = names(t)
    need = np.unique(demo[t["hit"]])
    archive = {}
    if PATH.exists():
        with np.load(PATH) as f:
            archive = dict(f)
    path = {name.replace("/", "_"): p for p, name in sources()}
    for k, name in enumerate(need):
        if name in archive or (part is not None and k % 2 != part):
            continue
        parsed = dict(
            DemoParser(str(path[name])).parse_events(
                ["player_hurt", "player_death"], player=["duck_amount", "X", "Y", "Z"]
            )
        )
        parts = []
        for kind, key in enumerate(("player_hurt", "player_death")):
            ev = parsed[key]
            ev = ev[ev.weapon.str.removeprefix("weapon_").isin(GUNS)]
            ev = ev.dropna(subset=["attacker_steamid", "user_steamid"])
            if not kind:
                ev = ev[ev.dmg_health > 0]
            tick = ev.tick.to_numpy(int)
            poses = ev[
                [who + "_" + field for who in ("attacker", "user") for field in ("X", "Y", "Z", "duck_amount")]
            ].to_numpy(float)
            thru = ev.thrusmoke.fillna(False).to_numpy(int) if kind else np.full(len(ev), -1)
            pen = ev.penetrated.fillna(-1).to_numpy(int) if kind else np.full(len(ev), -1)
            # Local ordered pairs need only be unique within this demo.
            pair = ev.groupby(["attacker_steamid", "user_steamid"]).ngroup().to_numpy()
            parts.append(np.c_[tick, kind + np.zeros(len(ev)), pair, ev.dmg_health.to_numpy(int), thru, pen, poses])
        archive[name] = np.vstack(parts)
        if k % 6 == 0:
            np.savez(PATH, **archive)
            print("demos", len(archive), len(need), flush=True)
    np.savez(PATH, **archive)
    print("events", len(archive), len(need), flush=True)


def outcome(t):
    return (t["lead"] >= 64) & (t["lead"] <= 192) & (t["lead"] < t["other_hit"])


def crossing(eye, body, center):
    """Parametric distance to a finite eye-to-torso segment."""
    scale = np.array([144, 144, 100])
    a = eye[..., :3].copy().astype(float)
    b = body[..., :3].copy().astype(float)
    a[..., 2] += 64 - 18 * eye[..., 3]
    b[..., 2] += 45 - 14 * body[..., 3]
    axis = (b - a) / scale
    delta = (center + np.array([0, 0, 60]) - a) / scale
    fraction = ((delta * axis).sum(-1) / np.maximum((axis * axis).sum(-1), 1e-12)).clip(0, 1)
    return np.linalg.norm(delta - fraction[..., None] * axis, axis=-1)


def pressure(z):
    from firstrike16 import I, J

    with np.load(OUT / "edgeboard-local.npz") as f:
        k = z["k"]
        np.testing.assert_array_equal(f["r"][k], z["r"])
        v = f["state"][k]
        cue = f["cue"][k]
        valid = f["valid"][k]
    i = z["i"][:, None]
    j = z["j"][:, None]
    inside = ((i == I) & (j == J)) | ((i == J) & (j == I))
    others = valid & ~inside
    assert (inside & valid).sum() == 2 * len(i)
    near = v[:, :, 0]
    aim = v[:, :, 2]
    visible = v[:, :, 9]
    ready = v[:, :, 16]
    danger = visible * ready * aim
    signs = []
    for value in (near, near * aim, visible * aim, danger, near * danger, near * cue[:, :, 0], cue[:, :, 6]):
        signs.append((others * value).max(1))
    signs.append((visible * others).sum(1))
    return np.stack(signs, 1)


def motion(z, current):
    from history16 import development

    h = development()[1]
    r = z["r"]
    idx = np.arange(len(r))[:, None]
    pair = np.c_[z["i"], z["j"]]
    x = current[idx, pair][:, :, [0, 1, 2, 11]]
    y = h[r[:, None], -2, pair][:, :, [0, 1, 2, 11]]
    d = x - y
    d[..., 3] = 0
    d *= np.minimum(1, 125 / np.linalg.norm(d[..., :3], axis=2).clip(1))[..., None]

    def projection(sign):
        a = []
        for scale in (0, 1, 2):
            p = x + sign * scale * d
            gap = crossing(p, p[:, ::-1], z["xyz"][:, None])
            if not scale:
                assert (gap.min(1) <= 1).all()
            else:
                a.extend([gap.min(1).clip(0, 3), gap.min(1) > 1])
        return np.stack(a, 1)

    return projection(1), projection(-1)


def models(z, t):
    for key in ("r", "k", "i", "j", "age", "xyz", "clear", "fired"):
        np.testing.assert_array_equal(t[key], z[key])
    np.testing.assert_array_equal(t["x"], z["pose"])
    raw = design(z)["build"]
    compete = pressure(z)
    x = np.c_[raw, compete]
    age = z["age"]

    def band(a):
        return np.column_stack([(a >= 18) & (a < 20), a >= 20])

    own = band(age)
    front, back = motion(z, t["x"])
    # Exploratory low-dimensional fit for the sparse timely outcome.
    small = np.c_[
        raw[:, 0],
        raw[:, 2:4].mean(1),
        raw[:, 16:18].sum(1),
        raw[:, 22:24].mean(1),
        raw[:, 38:40].sum(1),
        t["fired"],
        age < 1,
        compete[:, 3],
        compete[:, -1],
        front[:, 2],
    ]
    return dict(
        prevalence=np.zeros((len(age), 1)),
        small=small,
        small_band=np.c_[small, own],
        small_early=np.c_[small, band(age + 5)],
        small_wrong=np.c_[small, band(z["wrong_age"])],
        build=x,
        band=np.c_[x, own],
        early=np.c_[x, band(age + 5)],
        wrong=np.c_[x, band(z["wrong_age"])],
        ramp=np.c_[x, ((age - 15) / 3).clip(0, 1)],
        plain=raw,
        plain_band=np.c_[raw, own],
        displacement=np.c_[x, front],
        moving=np.c_[x, front, own],
        back=np.c_[x, back, own],
    )


def observed(t):
    """Retrospective labels, never used by design or predictive fit."""
    sample = t["hit"]
    n = len(sample)
    age = t["age"]
    keep = t["lead"]
    names_ = names(t)
    impact = np.full((n, 2, 4), np.nan)
    source = np.zeros((n, 2, 4))
    expiry = np.full(n, np.nan)
    other = np.zeros(n, bool)
    through = np.full(n, -1)
    penetration = np.full(n, -1)
    kill_tick = np.full(n, 999)
    kill_contact = np.full(n, -1)
    kill_gap = np.full(n, np.nan)
    with np.load(PATH) as f:
        groups = {k: f[k] for k in np.unique(names_[sample])}
    for key in np.unique(names_[sample]):
        log = groups[key]
        with np.load(OUT / "smokecenters_local" / f"{key}.npz") as f:
            start, end, bounds = f["start"], f["end"], f["rounds"]
        for h in np.flatnonzero(sample & (names_ == key)):
            now = t["tick"][h]
            begin, stop = bounds[t["round"][h] - 1]
            issue = now - int(64 * age[h])
            center = t["xyz"][h]
            match = (start[:, 0] == issue) & (abs(start[:, 2:] - center).max(1) < 0.01)
            assert match.sum() == 1 and issue >= begin
            entity = start[np.flatnonzero(match)[0], 1]
            until = end[(end[:, 1] == entity) & (end[:, 0] >= issue) & (end[:, 0] <= stop), 0]
            if len(until):
                expiry[h] = until.min() - now
                assert expiry[h] > 0
            i, j = t["i"][h], t["j"][h]
            for k, v in ((i, j), (j, i)):
                if t["gun"][h, v] and t["killer"][h, v] == k:
                    death = t["deaths"][h, v]
                    if death >= kill_tick[h]:
                        continue
                    kill_tick[h] = death
                    kill_gap[h] = np.nan
                    q = log[(log[:, 0] == now + death) & (log[:, 1] == 1)]
                    through[h] = penetration[h] = kill_contact[h] = -1
                    if len(q) == 1:
                        through[h] = int(q[0, 4])
                        penetration[h] = int(q[0, 5])
                        kill_gap[h] = crossing(q[0, 6:10], q[0, 10:14], center)
                        kill_contact[h] = int(kill_gap[h] <= 1)
            # Resolve one unique gun pair at the exact first pair hit.
            # Ambiguous events remain in the scored study.
            when = now + keep[h]
            q = log[(log[:, 0] == when) & (log[:, 1] == 0)]
            assert len(q)
            if np.unique(q[:, 2]).size != 1:
                continue
            lead = t["times"][h]
            if lead[0] == lead[1]:
                continue
            slot = lead.argmin()
            if q[:, 3].sum() != t["damage"][h, slot]:
                continue
            attacker, victim = (i, j) if slot == 0 else (j, i)
            impact[h] = q[0, 6:].reshape(2, 4)
            source[h] = t["x"][h, [attacker, victim]][:, [0, 1, 2, 11]]
            # Other centers active at impact, including later detonations.
            recent = (start[:, 0] >= begin) & (start[:, 0] <= when) & (start[:, 0] > when - 23 * 64) & ~match
            for a, num, *location in start[recent]:
                if ((end[:, 1] == num) & (end[:, 0] >= a) & (end[:, 0] <= when)).any():
                    continue
                if crossing(impact[h, 0], impact[h, 1], np.asarray(location)) <= 1:
                    other[h] = True
                    break
    aligned = np.isfinite(impact).all((1, 2))
    x = t["xyz"]
    at_start = crossing(source[:, 0], source[:, 1], x) <= 1
    at_hit = crossing(impact[:, 0], impact[:, 1], x) <= 1
    moved = np.linalg.norm(source[:, :, :3] - impact[:, :, :3], axis=2)
    shooter_only = crossing(impact[:, 0], source[:, 1], x) > 1
    target_only = crossing(source[:, 0], impact[:, 1], x) > 1
    return dict(
        aligned=aligned,
        source=source,
        impact=impact,
        at_start=at_start,
        at_hit=at_hit,
        other=other,
        expiry=expiry,
        through=through,
        penetration=penetration,
        kill_tick=kill_tick,
        kill_contact=kill_contact,
        kill_gap=kill_gap,
        moved=moved,
        shooter_only=shooter_only,
        target_only=target_only,
    )


def intervals(frame, mask, values):
    return stats(frame.iloc[mask], np.asarray(values)[mask])


def score(z, t, s, test, bank, rows):
    frame = z["frame"]
    y = outcome(t)
    p = bank["band"]
    age = t["age"]
    quiet = ~t["fired"]

    def compare(scope, mask, tests):
        trial = mask & test
        if trial.sum() < 2:
            return
        for ref, key in tests:
            old = bank[ref]
            new = bank[key]
            a = (old - y) ** 2
            b = (new - y) ** 2

            def rate(v):
                return v[trial].mean()

            def nll(v):
                u = np.where(y, v, 1 - v)
                return -rate(np.log(u.clip(1e-12)))

            def calibration(v):
                g = (10 * v[trial]).astype(int).clip(0, 9)
                return abs(np.bincount(g, v[trial] - y[trial])).sum() / trial.sum()

            d = frame.iloc[trial]
            rows.append(
                dict(
                    task="prediction",
                    split=s,
                    scope=scope,
                    ref=ref,
                    model=key,
                    n=trial.sum(),
                    series=d.series.nunique(),
                    rounds=len(d.drop_duplicates(["series", "demo", "round"])),
                    hits=y[trial].sum(),
                    forecast=rate(new),
                    rate=rate(y),
                    ref_forecast=rate(old),
                    base=rate(a),
                    score=rate(b),
                    gain=rate(a - b),
                    ref_nll=nll(old),
                    nll=nll(new),
                    ref_ece=calibration(old),
                    ece=calibration(new),
                    **intervals(frame, trial, a - b),
                )
            )

    main = [("build", "band")]
    controls = [
        ("wrong", "band"),
        ("early", "band"),
        ("ramp", "band"),
        ("plain", "plain_band"),
        ("plain", "build"),
        ("plain_band", "band"),
        ("displacement", "moving"),
        ("back", "moving"),
        ("band", "moving"),
        ("prevalence", "band"),
        ("prevalence", "small"),
        ("prevalence", "small_band"),
        ("band", "small_band"),
        ("small", "small_band"),
        ("small_early", "small_band"),
        ("small_wrong", "small_band"),
    ]
    compare("all", test, main + controls)
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = select(z, np.ones(len(y)), test)
    assert len(np.unique(group[first])) == first.sum()
    masks = dict(
        quiet=quiet,
        busy=~quiet,
        first=first,
        young=age < 15,
        ramp=(age >= 15) & (age < 18),
        band=(age >= 18) & (age < 20),
        old=age >= 20,
        quiet_band=quiet & (age >= 18) & (age < 20),
        silent=quiet & z["no_look"] & z["double"],
        alternative=z["alt"],
    )
    if s == "strict":
        for m in frame["map"].unique():
            masks["omit_" + m] = ~frame["map"].eq(m).to_numpy()
    for key, m in masks.items():
        compare(key, m, main + [("wrong", "band")] if key == "alternative" else main)
    if s == "strict":
        for j in range(5):
            compare("bin" + str(j), (p >= j * 0.1) & ((p < (j + 1) * 0.1) | (j == 4)), main)

    def alerts(scope, key, p, chosen, fitted=True):
        m = chosen & test
        if not m.any():
            return
        assert len(np.unique(group[m])) == m.sum()
        first = t["lead"][m]
        other = t["other_hit"][m]
        hits = y[m]
        early = first < 64
        stolen = (first >= 64) & (first <= 192) & (other <= first)
        blank = first == 999
        assert hits.sum() + early.sum() + stolen.sum() + blank.sum() == m.sum()
        ci = intervals(frame, m, y.astype(float))
        rows.append(
            dict(
                task="alerts",
                scope=scope,
                model=key,
                split=s,
                n=m.sum(),
                series=frame.series[m].nunique(),
                hits=hits.sum(),
                rate=hits.mean(),
                forecast=p[m].mean() if fitted else np.nan,
                rate_low=ci.get("series_low"),
                rate_high=ci.get("series_high"),
                too_soon=early.sum(),
                other_before_or_tie=stolen.sum(),
                no_pair=blank.sum(),
                median_lead=np.median(first[hits]) / 64 if hits.any() else np.nan,
            )
        )

    models_ = {key: bank[key] for key in ("build", "band", "early", "wrong", "moving", "ramp", "small", "small_band")}
    if s == "strict":
        models_.update(teak=t["fade"])
    for key, v in models_.items():
        cutoff = 0.5 if key == "teak" else 0.2
        alerts("first_threshold", key, v, select(z, v, test, cutoff), key != "teak")
        alerts("quiet_threshold", key, v, select(z, v, quiet & test, cutoff), key != "teak")
        peak = np.full(group.max() + 1, -1.0)
        np.maximum.at(peak, group[test], v[test])
        if (peak >= 0).sum() >= 50:
            threshold = np.sort(peak)[-50]
            chosen = select(z, v, test, threshold)
            assert chosen.sum() == 50
            alerts("volume50", key, v, chosen, key != "teak")
    alerts("age18_20", "age", age, select(z, age, (age < 20) & test, 18), False)
    alerts("quiet_age18_20", "age", age, select(z, age, (age < 20) & quiet & test, 18), False)


def flags(z, t, a, rows):
    """Exploratory conditional flag rate by smoke age at the actual pair kill."""
    age = t["age"] + a["kill_tick"] / 64
    known = a["through"] >= 0
    present = ~(a["expiry"] <= a["kill_tick"])
    seen = (a["kill_contact"] == 1) & known & present
    first = a["kill_tick"] == t["lead"]
    frame = z["frame"]
    out = a["through"].astype(float)
    expiry = t["age"] + a["expiry"] / 64
    mask = np.isfinite(expiry)
    distinct = len(
        set(
            zip(
                t["series"][mask],
                t["demo"][mask],
                t["round"][mask],
                t["tick"][mask] + a["expiry"][mask],
                *t["xyz"][mask].T,
                strict=True,
            )
        )
    )
    rows.append(
        dict(
            unique_centers=distinct,
            task="event",
            scope="expiry",
            split="strict",
            n=mask.sum(),
            series=frame.series[mask].nunique(),
            min_age=expiry[mask].min(),
            max_age=expiry[mask].max(),
            median_age=np.median(expiry[mask]),
        )
    )
    keys = frame.loc[known, ["series", "demo", "round"]].copy()
    keys["tick"] = (t["tick"] + a["kill_tick"])[known]
    assert not keys.duplicated().any()
    for scope, m in dict(
        screened=seen,
        first=seen & first,
        interior=seen & (a["kill_gap"] <= 0.75),
        observed_end=seen & mask,
        outside=known & present & ~seen,
    ).items():
        for low, high in ((0, 20), (20, 21), (21, 22)):
            sel = m & (age >= low) & (age < high)
            if not sel.any():
                continue
            ci = intervals(frame, sel, out)
            # A percentile bootstrap collapses at 0 or 1.
            vary = out[sel].min() != out[sel].max()
            rows.append(
                dict(
                    task="flag",
                    scope=scope,
                    split="strict",
                    n=sel.sum(),
                    series=frame.series[sel].nunique(),
                    min_age=low,
                    max_age=high,
                    thru=out[sel].sum(),
                    rate=out[sel].mean(),
                    rate_low=ci.get("series_low") if vary else np.nan,
                    rate_high=ci.get("series_high") if vary else np.nan,
                )
            )
        before = m & (age < 20)
        after = m & (age >= 21) & (age < 22)
        both = before | after
        code, names_ = pd.factorize(frame.series[both])

        def sums(sel, weights, code=code, both=both):
            return np.bincount(code, sel[both] * weights[both])

        if min(before.sum(), after.sum()) < 2:
            continue
        n = len(names_)
        draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)

        def draw(sel, draws=draws, sums=sums):
            den = draws @ sums(sel, np.ones(len(sel)))
            return draws @ sums(sel, out) / np.where(den > 0, den, np.nan)

        lower, upper = np.nanquantile(draw(before) - draw(after), [0.025, 0.975])
        if min(np.unique(out[before]).size, np.unique(out[after]).size) < 2:
            lower = upper = np.nan
        rows.append(
            dict(
                task="flag_gap",
                scope=scope,
                split="strict",
                n=both.sum(),
                series=n,
                gain=out[before].mean() - out[after].mean(),
                series_low=lower,
                series_high=upper,
            )
        )


def audit(z, t, a, p, rows):
    clean = outcome(t)
    band = (t["age"] >= 18) & (t["age"] < 20)
    before = a["expiry"] <= t["lead"]
    crossed = a["at_hit"]
    annotated = a["through"] >= 0
    same = a["kill_tick"] == t["lead"]
    through = a["through"] == 1
    at_kill = a["kill_contact"] == 1
    considered = np.ones(len(clean), bool)
    call = select(z, p, considered, 0.2)
    masks = dict(
        hit=t["hit"],
        clean=clean,
        early=t["lead"] < 64,
        clean_young=clean & (t["age"] < 18),
        clean_band=clean & band,
        clean_old=clean & (t["age"] >= 20),
        quiet_clean=clean & ~t["fired"],
        alert_hits=t["hit"] & call,
        alert_clean=clean & call,
        band_hits=t["hit"] & band,
        band_late=t["hit"] & band & (t["lead"] >= 64),
    )
    masks["clean_expired"] = clean & before
    masks["clean_active_crossed"] = clean & a["aligned"] & a["at_start"] & ~before & crossed
    masks["clean_active_open"] = clean & a["aligned"] & a["at_start"] & ~before & ~crossed
    for key, m in masks.items():
        ok = m & a["aligned"]
        start = ok & a["at_start"]
        moves = start & ~crossed & ~before
        kill = m & annotated
        first = kill & same

        def count(mask):
            return np.count_nonzero(mask)

        def median(mask, v):
            return np.median(v[mask]) if mask.any() else np.nan

        row = dict(
            task="audit",
            scope=key,
            split="strict",
            n=count(m),
            series=np.unique(t["series"][m]).size,
            aligned=count(ok),
            initially_open=count(ok & ~a["at_start"]),
            screened=count(start),
            expired_only=count(start & before & crossed),
            expired_moved=count(start & before & ~crossed),
            moved_only=count(moves),
            remained=count(start & ~before & crossed),
            no_expiry_record=count(start & ~np.isfinite(a["expiry"])),
            other_smoke=count(ok & a["other"]),
            attacker_sufficient=count(moves & a["shooter_only"]),
            victim_sufficient=count(moves & a["target_only"]),
            attacker_displacement=median(start, a["moved"][:, 0]),
            victim_displacement=median(start, a["moved"][:, 1]),
            kill=count(m & (a["kill_tick"] <= 192)),
            known_kill=count(kill),
            thru=count(kill & through),
            first_kill=count(first),
            first_thru=count(first & through),
            first_still=count(first & ~before & at_kill),
            first_still_thru=count(first & ~before & at_kill & through),
            thru_other=count(first & through & (before | ~at_kill)),
            penetrated=count(kill & (a["penetration"] > 0)),
        )
        assert row["screened"] == sum(row[k] for k in ("expired_only", "expired_moved", "moved_only", "remained"))
        rows.append(row)


def main():
    z = read()
    t = tape()
    np.testing.assert_array_equal(outcome(t), (z["tick"] >= 64) & (z["tick"] <= 192) & (z["tick"] < t["other_hit"]))
    models_ = models(z, t)
    rows = []
    for s in SPLITS:
        test, bank, _ = predict(z, s, models_, outcome(t))
        score(z, t, s, test, bank, rows)
        if s == "strict":
            assert test.all()
            primary = bank["band"]
            compact = bank["small_band"]
    a = observed(t)
    audit(z, t, a, primary, rows)
    flags(z, t, a, rows)
    f = pd.DataFrame(rows)
    print(
        f.query("ref=='build' and scope=='all'")[
            ["split", "n", "hits", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    f.to_csv(OUT / "balsacue.csv", index=False, float_format="%.10f")
    np.savez(
        OUT / "balsacue-local.npz",
        **{k: t[k] for k in ("r", "i", "j", "tick")},
        band=primary,
        small_band=compact,
        clean=outcome(t),
        alert=select(z, primary, np.isfinite(primary), 0.2),
        **a,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(int(sys.argv[1]))
    else:
        main()
