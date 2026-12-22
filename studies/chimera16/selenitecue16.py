"""Selenite. Do quiet teammates turn differently after suppressed fire?

Development spectator study. Conditioning uses only the wound tick and
earlier. The weapon_fire silenced field distinguishes reported suppressor
status. Neither playback nor a listener's perception is measured. Helper
and shooter locations are replay-only. Stage extracts only unique firearm
ticks per demo and their class, without player IDs or names. Use an empty
temporary directory per run set. Extraction may be sharded serially.

Primary. On the first unambiguous report after a half second without
this shooter firing, with no other shot in the prior eight ticks or now,
forecast the quiet helper's first signed 25 degree turn through +32.
Does allowing directional weight to differ for suppressed fire, as a
function of distance, improve held three-category Brier over learning
distance effects with any weapon? Both have suppression, teammate and
movement context. Exclude potential screens at four sampled instants.
No conditioning on later survival, fire, turns or motion. Require a
single actual firearm emission from the shooter at the injury tick and
none in -7..-1, no earlier emission from them in -31..-1. Quiet and
screen rules follow Labradorite, including two or more living helpers.
Use off-axis sectors 30..150 degrees, even beyond the prior assumed 2k
radius. First sampled turn at +8,16,24,32 ticks, missing after death
counts no new turn. Additional endpoints use real helper damage by 128
ticks (clean requires survival) and a surviving trade as in Labradorite.

Status vs any is primary. Both see unsigned sector, actual distance
bands, reported suppressor flag, M4 family, side, prior anonymous sector
and motion, stance, projected friendly lanes, and wounded ally geometry.
Any learns signed direction effects modified by range, side and M4.
Status adds signed direction by silenced flag and range. Rotate uses
the previous same-demo eligible injury for this shooter side and M4
class (missing treated as zero). Peer substitutes another ally's sign.
Base drops all direct current gun signs. Nominal adds signed bearings
only within 2k units, short cuts the suppressed radius to 1k, unlimited
keeps all. Ridge on training folds only. Strict excludes shared teams,
event and map. Team and map refits overlap the same development demos.
Positive score differences reduce Brier. Whole-series intervals fix
fits. No reserved data or inference of actual hearing.

Calls are the highest predicted turn side and helper at the first
crossing per round. Lead is median seconds to correct turn. Before_shot
includes helpers who never fire. Matched diagnostics restrict to M4
family where the initial and -32 tick aim are on the same off-axis side
of the frozen source. Within unsigned angle, relative ally side and
500-unit distance bins (last open at 2500), overlap-weight each status
by its opposite share, drop bins with no overlap and freeze weights
for series resampling. Diff is normal minus suppressed. Turn net is
toward-side minus away-side, not final alignment. Prior uses -32 toward
-16,-8,0, shift subtracts prior from 0 toward +16,+24,+32. Early ends at
+16, late subtracts early from that latter post-interval net. Neither
weapon choice, position nor concurrent cues are randomized.

Exploratory follow-up after reviewing first-turn scores. Delayed requires
the first sharp turn to land on +24 or +32. Earlier turns stay as null.
The compact falloff keeps just one signed direction term, twice the
sector sine times exp(-range/1100), to reduce variance. Ally substitutes
the wounded teammate's direction at the same range weight. Still requires
under 10 degrees net yaw change from both -8 and -16. Calls evaluate
timing for forecast use, no personal-shot requirement. Coordinate
examples are selected after scoring and are not population estimates.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from epidotecue16 import norm
from fireclock16 import GUNS, DemoParser, sources
from garnetcue16 import stats
from history16 import OUT, development
from labradoritecue16 import base, load, sine, wrap
from onyxcue16 import alerts
from peonycue16 import slot
from varisciteview16 import ridge


def names():
    d = development()[0]
    keys = sorted(set(d.series.astype(str) + "/" + d.demo))
    assert len(keys) == 83
    return keys


def stage(root, start, end):
    ks = names()
    paths = {n: p for p, n in sources() if n in ks}
    assert len(paths) == len(ks)
    root.mkdir(exist_ok=True)
    for j in range(start, end):
        dest = root / f"fire{j}.npz"
        if dest.exists():
            continue
        f = DemoParser(str(paths[ks[j]])).parse_event("weapon_fire")
        weapon = f.weapon.str.removeprefix("weapon_")
        guns = f.loc[weapon.isin(GUNS), ["tick", "silenced"]].copy()
        assert not guns.isna().any().any()
        guns["m4"] = weapon.loc[guns.index].isin(["m4a1", "m4a1_silencer"])
        guns["usp"] = weapon.loc[guns.index].eq("usp_silencer")
        guns = guns.loc[~guns.tick.duplicated(False)]
        np.savez(dest, events=guns.to_numpy(dtype=int), name=ks[j])
        if j % 5 == 4:
            print(j + 1, flush=True)


def reports(t, c, root):
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        shooter = a["x"][e, 5, t["k"], :3]
    g = c["g"]
    rng = norm(shooter[g] - c["p"][:, 5, :3])
    # Use actual firearm emissions. No other same-tick shooter allowed.
    with np.load(OUT / "popfire-local.npz") as cache:
        event = cache["events"]
    ev = event[(event[:, 4] == 1) & (event[:, 5] == 2)]
    n = len(t["r"])
    l, h = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    idx = np.repeat(np.arange(n), size)
    pos = np.arange(len(idx)) + (l - size.cumsum() + size)[idx]
    lag = ev[pos, 1] - t["tick"][idx]
    same = t["k"][idx] == ev[pos, 2]

    def num(cond):
        return np.bincount(idx[cond], minlength=n)

    event = (num((lag == 0) & same) == 1) & (num((lag >= -7) & (lag <= 0)) == 1)
    fresh = num((lag >= -31) & (lag < 0) & same) == 0
    alone = num((lag >= -31) & (lag < 0)) == 0
    names_by_row = t["frame"].series.astype(str) + "/" + t["frame"].demo
    ks = names()
    attributes = np.full((n, 3), -1)
    for name, i in names_by_row.groupby(names_by_row).indices.items():
        with np.load(root / f"fire{ks.index(name)}.npz") as f:
            assert str(f["name"]) == name
            shots = f["events"]
        q = pd.Index(shots[:, 0]).get_indexer(t["tick"][i])
        v = q >= 0
        attributes[i[v]] = shots[q[v], 1:]
    matched = attributes[:, 0] >= 0
    print("event counts", event.sum(), (event & ~matched).sum(), (event & fresh).sum(), flush=True)
    event &= matched
    silent, m4, usp = (attributes[g] == 1).T
    sector = wrap(np.floor((c["target"] + 15) / 30) * 30)
    eligible = c["ok"] & c["clear"] & event[g] & (abs(sector) >= 30) & (abs(sector) <= 150)
    m = eligible & fresh[g]
    gap = (abs(c["rel"]) >= 30) & (abs(c["rel"]) <= 150) & (sector * c["rel"] < 0)
    r = t["r"][g]
    tick = t["tick"][g]
    return dict(
        g=g,
        r=r,
        tick=tick,
        sector=sector,
        rng=rng,
        m=m,
        eligible=eligible,
        away=gap,
        alone=alone[g],
        silent=silent,
        m4=m4,
        usp=usp,
    )


def signals(t, c):
    motion, screen, h = base(t, c)
    # Prior and current anonymous step sectors. No current gun sectors.
    audio = c["audio"]
    extra = np.c_[audio[:, 0].reshape(len(motion), -1), audio[:, 1, 1:].reshape(len(motion), -1)]
    return np.c_[motion, screen, extra], h


def build(z, c, t, core, h):
    rng = z["rng"]
    a = z["sector"]
    hush = z["silent"]
    suppress = hush.astype(float)
    near = np.exp(-rng / 1100)
    k = np.clip((rng - 500) / 1600, 0, 1)
    rad = np.c_[near, k, np.maximum(0, 1 - rng / 1000), rng < 1000, rng < 2000, rng < 3000]
    band = np.c_[np.abs(a) == 30, np.abs(a) == 60, np.abs(a) == 90, np.abs(a) == 120, np.abs(a) == 150]
    ct = t["k"][z["g"]] >= 5
    general = np.c_[
        core,
        ct,
        rad,
        band,
        suppress,
        z["m4"],
        rad * suppress[:, None],
        band * suppress[:, None],
        sine(h["rel"]) * suppress,
        h["near"] * suppress,
        h["front"] * suppress,
        sine(h["rel"]) * near,
    ]

    def bearing(a):
        sign = np.sign(a)
        return np.c_[
            sign,
            sine(a),
            sign[:, None] * band,
            sign * h["near"],
            sign * abs(h["lateral"]),
            sign * abs(np.clip(h["turn8"] / 10, -1, 1)),
            sign * h["front"],
            sign * (np.abs(h["turn"]) < 10),
            sign * ct,
            sign * z["m4"],
            sign * ct * near,
            sign * near * h["near"],
        ]

    def distance(a):
        return np.c_[bearing(a), np.sign(a)[:, None] * rad]

    def context(s):
        return np.c_[np.sign(a), sine(a), np.sign(a)[:, None] * rad] * s[:, None]

    # Prior same-demo, same-side and same-M4-class status. Use zero if missing.
    index = np.arange(len(t["r"]))
    for group in np.unique(t["group"]):
        for side in [0, 1]:
            for m4 in [0, 1]:
                ids = np.unique(z["g"][z["m"] & (t["group"][z["g"]] == group) & (ct == side) & (z["m4"] == m4)])
                order = ids[np.lexsort((t["tick"][ids], t["r"][ids]))]
                index[order[1:]] = order[:-1]
                index[order[:1]] = -1
    analog = index[z["g"]]
    alternate = suppress[t["begin"][analog]] * (analog >= 0)
    d = distance(a)
    models = {
        "base": general,
        "any": np.c_[general, d],
        "status": np.c_[general, d, context(suppress)],
        "rotate": np.c_[general, d, context(alternate)],
        "peer": np.c_[general, distance(z["sector"][t["wrong"]])],
        "nominal": np.c_[general, bearing(a) * (rng <= 2000)[:, None]],
        "short": np.c_[general, bearing(a) * (rng <= np.where(hush, 1000, 2000))[:, None]],
        "falloff": np.c_[general, 2 * near * sine(a)],
        "ally": np.c_[general, 2 * near * sine(h["rel"])],
        "unlimited": np.c_[general, bearing(a)],
    }
    return models


def diagnostic(z, c, rows):
    # Comparison for CT M4A1-S and M4A4 weapon labels. Align pre-period
    # and post-period to the frozen world-space report bearing at impact.
    from garnetcue16 import draws

    side = np.sign(z["sector"])
    pre = wrap(c["target"] + c["yaw"] - c["p"][:, 1, 3])
    consistent = (side * pre >= 15) & (side * pre <= 165)

    def change(start, frames):
        delta = wrap(c["p"][:, frames, 3] - c["p"][:, start, 3, None])
        valid = c["p"][:, frames, 5] > 0
        sharp = (abs(delta) >= 25) & valid
        return np.sign(delta[np.arange(len(delta)), sharp.argmax(1)]) * sharp.any(1) * side

    early = change(5, [6, 7])
    past = change(1, [2, 3, 5])
    after = change(5, [7, 8, 9])
    turn = np.sign(c["turn"]) * side
    hit = c["y"]["hit"].astype(float)
    results = dict(net=turn, prior=past, early=early, late=after - early, shift=after - past, hit=hit)
    rng = z["rng"]
    bins = np.digitize(rng, [500, 1000, 1500, 2000, 2500])
    region = np.digitize(rng, [1000, 2000])
    # Match on coarse distance, unsigned azimuth, and relative ally side.
    cells = np.ravel_multi_index(
        (bins, (abs(z["sector"]) >= 90).astype(int), (side * c["rel"] > 0).astype(int)), (6, 2, 2)
    )
    for study, keep in {"all": z["m"], "m4": z["m"] & z["m4"], "clean": z["m"] & z["alone"] & c["silent"]}.items():
        for name, where in [
            ("any", keep),
            ("near", keep & (region == 0)),
            ("middle", keep & (region == 1)),
            ("far", keep & (region == 2)),
            ("ally_opposite", keep & z["away"]),
        ]:
            for tag in [False, True]:
                u = np.flatnonzero(where & (z["silent"] == tag))
                if len(u) < 15:
                    continue
                rows.append(
                    dict(
                        test="turn",
                        subset=study,
                        scope=name,
                        model="suppressed" if tag else "normal",
                        n=len(u),
                        wounds=len(np.unique(z["g"][u])),
                        same=(turn[u] > 0).sum(),
                        opposite=(turn[u] < 0).sum(),
                        mean=turn[u].mean(),
                        early=early[u].mean(),
                        hit=hit[u].mean(),
                        trade=c["y"]["trade"][u].mean(),
                        **stats(c["f"].iloc[u], turn[u]),
                    )
                )
            if study != "m4":
                continue
            u = np.flatnonzero(where & consistent)
            x = z["silent"][u].astype(int)
            counts = np.bincount(2 * cells[u] + x, minlength=48).reshape(-1, 2)
            n0, n1 = counts[cells[u]].T
            weight = np.where(x, n0, n1) / (n0 + n1)
            use = weight > 0
            weight = weight[use]
            u = u[use]
            x = x[use]
            if len(u) < 60:
                continue
            code = pd.factorize(c["f"].series.iloc[u])[0]
            B = draws(code.max() + 1)
            W = [weight * (x == j) for j in [0, 1]]
            D = [B @ np.bincount(code, w) for w in W]
            assert np.isclose(W[0].sum(), W[1].sum())
            for k, v in results.items():
                y = v[u]
                normal, hush = [np.average(y, weights=w) for w in W]
                a, b = [(B @ np.bincount(code, w * y)) / den.clip(min=1e-9) for w, den in zip(W, D)]
                ci = np.quantile((a - b)[(D[0] > 0) & (D[1] > 0)], [0.025, 0.975])
                rows.append(
                    dict(
                        test="matched",
                        subset=study,
                        scope=name,
                        model=k,
                        n=len(u),
                        suppressed=x.sum(),
                        wounds=len(np.unique(z["g"][u])),
                        normal=normal,
                        hush=hush,
                        diff=normal - hush,
                        series_n=B.shape[1],
                        series_low=ci[0],
                        series_high=ci[1],
                    )
                )


def evaluate(t, c, z, models, rows):
    g = z["g"]
    late = c["turn"] * (c["lead"] >= 24)
    y = np.c_[
        c["turn"] > 0,
        c["turn"] < 0,
        c["turn"] == 0,
        c["y"]["hit"],
        c["y"]["trade"],
        c["y"]["clean"],
        late > 0,
        late < 0,
        late == 0,
    ].astype(float)
    m = z["m"]
    s = z["silent"]
    fold = t["folds"]
    pred = {}
    for k, X in models.items():
        est = ridge(X, y, m, t["group"][g], fold, 95, True)
        for split, p in est.items():
            p = np.clip(p, 0.0001, 0.9999)
            p[:, :3] /= p[:, :3].sum(1, keepdims=True)
            p[:, 6:9] /= p[:, 6:9].sum(1, keepdims=True)
            pred.setdefault(split, {})[k] = p
    scopes = {
        "all": m,
        "still": m & c["still"],
        "opposite": m & z["away"],
        "suppressed": m & s,
        "normal": m & ~s,
        "m4": m & z["m4"],
        "m4_suppressed": m & z["m4"] & s,
        "silent_step": m & c["silent"] & z["alone"],
        "near": m & (z["rng"] < 1000),
        "middle": m & (z["rng"] >= 1000) & (z["rng"] < 2000),
        "far": m & (z["rng"] >= 2000),
        "first": np.zeros(len(m), bool),
    }
    scopes["first"][alerts(z, 0, m, -z["rng"])] = True
    pairs = [
        ("falloff", "base"),
        ("falloff", "nominal"),
        ("falloff", "ally"),
        ("status", "any"),
        ("status", "rotate"),
        ("status", "base"),
        ("any", "peer"),
        ("any", "base"),
        ("any", "nominal"),
        ("short", "nominal"),
        ("unlimited", "nominal"),
        ("status", "nominal"),
    ]
    for split, bank in pred.items():
        for label, A in {
            "turn": slice(0, 3),
            "delayed": slice(6, 9),
            "hit": slice(3, 4),
            "trade": slice(4, 5),
            "clean": slice(5, 6),
        }.items():
            loss = {k: ((y[:, A] - p[:, A]) ** 2).sum(1) for k, p in bank.items()}
            for model, ref in pairs:
                for key, q in scopes.items():
                    if label == "delayed" and (
                        (model, ref)
                        not in {
                            ("status", "any"),
                            ("falloff", "base"),
                            ("falloff", "nominal"),
                            ("falloff", "ally"),
                            ("any", "base"),
                        }
                        or key not in {"all", "still", "opposite", "m4_suppressed", "near", "far"}
                    ):
                        continue
                    if label not in {"turn", "delayed"} and (
                        key != "all"
                        or (model, ref)
                        not in {("status", "base"), ("status", "any"), ("short", "nominal"), ("falloff", "base")}
                    ):
                        continue
                    if key != "all" and (model, ref) not in {
                        ("falloff", "base"),
                        ("status", "any"),
                        ("short", "nominal"),
                        ("any", "base"),
                    }:
                        continue
                    idx = np.flatnonzero(q)
                    if len(idx) < 60:
                        continue
                    gain = (loss[ref] - loss[model])[idx]
                    rows.append(
                        dict(
                            test=label + "_score",
                            split=split,
                            model=model,
                            ref=ref,
                            scope=key,
                            n=len(idx),
                            wounds=len(np.unique(g[idx])),
                            err=loss[model][idx].mean(),
                            prev=loss[ref][idx].mean(),
                            diff=gain.mean(),
                            **stats(c["f"].iloc[idx], gain),
                        )
                    )
        for name in ("status", "any", "nominal", "short", "base", "falloff"):
            p = bank[name]
            side = p[:, :2].argmax(1)
            prob = p[:, :2].max(1)
            correct = y[np.arange(len(y)), side].astype(bool)
            for threshold in [0.2, 0.3, 0.4, 0.5]:
                idx = alerts(z, 0, m & (prob >= threshold), prob)
                if len(idx) < 5:
                    continue
                ok = idx[correct[idx]]
                rows.append(
                    dict(
                        test="calls",
                        model=name,
                        split=split,
                        scope="all",
                        n=len(idx),
                        threshold=threshold,
                        expected=prob[idx].mean(),
                        mean=correct[idx].mean(),
                        right=len(ok),
                        no_turn=(c["turn"][idx] == 0).sum(),
                        opposite=((c["turn"][idx] != 0) & ~correct[idx]).sum(),
                        hit=c["y"]["hit"][idx].mean(),
                        trade=c["y"]["trade"][idx].mean(),
                        fired=(c["shot"][idx] <= 128).sum(),
                        before_shot=(c["lead"][ok] < c["shot"][ok]).sum(),
                        lead=np.median(c["lead"][ok]) / 64 if len(ok) else 0.0,
                        **stats(c["f"].iloc[idx], correct[idx].astype(float)),
                    )
                )
            if split == "strict" and name == "status":
                examples(t, c, z, m, side, prob, correct, bank)

        for name in ["base", "falloff", "any"]:
            p = bank[name][:, 6:8]
            sign = p.argmax(1)
            prob = p.max(1)
            correct = y[np.arange(len(y)), sign + 6].astype(bool)
            for threshold in [0.10, 0.15, 0.20, 0.25]:
                idx = alerts(z, 0, m & (prob >= threshold), prob)
                if len(idx) < 5:
                    continue
                ok = idx[correct[idx]]
                rows.append(
                    dict(
                        test="delayed_calls",
                        model=name,
                        split=split,
                        scope="all",
                        n=len(idx),
                        threshold=threshold,
                        expected=prob[idx].mean(),
                        mean=correct[idx].mean(),
                        right=len(ok),
                        no_turn=(c["turn"][idx] == 0).sum(),
                        premature=(c["lead"][idx] < 24).sum(),
                        opposite=((late[idx] != 0) & ~correct[idx]).sum(),
                        hit=c["y"]["hit"][idx].mean(),
                        trade=c["y"]["trade"][idx].mean(),
                        fired=(c["shot"][idx] <= 128).sum(),
                        before_shot=(c["lead"][ok] < c["shot"][ok]).sum(),
                        lead=np.median(c["lead"][ok]) / 64 if len(ok) else 0.0,
                        **stats(c["f"].iloc[idx], correct[idx].astype(float)),
                    )
                )


def examples(t, c, z, m, side, prob, correct, bank):
    idx = alerts(z, 0, m & (prob >= 0.20), prob)
    g = z["g"]
    for key, q in {
        "m4_hit": correct & c["y"]["hit"] & z["m4"],
        "trade": correct & c["y"]["trade"],
        "m4_miss": ~correct & z["m4"],
        "distant": (z["rng"] > 2000) & correct,
        "m4_suppressed": z["m4"] & z["silent"] & correct,
        "miss": ~correct & z["silent"],
    }.items():
        sub = idx[q[idx]]
        if not len(sub):
            continue
        score = prob - bank["base"][np.arange(len(m)), side]
        i = sub[np.argmax(score[sub])]
        w = g[i]
        f = c["f"].iloc[i]
        print(
            "EX",
            key,
            f.demo,
            int(f["round"]),
            z["r"][i],
            z["tick"][i],
            slot(c["j"][i]),
            slot(t["k"][w]),
            "ally",
            slot(t["v"][w]),
            "suppressed",
            z["silent"][i],
            "M4",
            z["m4"][i],
            "range",
            round(z["rng"][i]),
            "sector",
            z["sector"][i],
            "ally_angle",
            round(c["rel"][i]),
            "yaw",
            round(c["yaw"][i]),
            "turn",
            round(c["turn"][i]),
            "sign",
            1 - 2 * side[i],
            "p/base",
            round(prob[i], 3),
            round(bank["base"][i, side[i]], 3),
            "dt turn shot hit victim_fell killed lost",
            *(int(c[k][i]) for k in ("lead", "shot", "hit", "victim_fell", "killed", "lost")),
            flush=True,
        )


def main(root):
    t, c = load()
    core, h = signals(t, c)
    z = reports(t, c, root)
    rows = []
    diagnostic(z, c, rows)
    models = build(z, c, t, core, h)
    evaluate(t, c, z, models, rows)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "selenitecue.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.test == "turn_score") & (out.scope == "all") & (out.split == "strict"),
            ["model", "ref", "n", "err", "prev", "diff", "series_low", "series_high"],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", type=Path)
    parser.add_argument("--extract", type=int, nargs=2, metavar=("FROM", "TO"))
    args = parser.parse_args()
    if args.extract:
        stage(args.stage, *args.extract)
    else:
        main(args.stage)
