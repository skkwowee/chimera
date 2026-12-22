"""Braunite. Does a quiet teammate gain a line to the same rival?

Development only, extending Pyrolusite. Keep eligible quiet responders
with no sampled screen at the reading and a quarter second earlier.
The nearest recent friendly shooter must have exactly one estimated
opponent on screen now. This is a spectator-selected cohort, including
the wound clocks. Do not use this criterion as a trigger for live tips.
The forecasts use only friendly states, public counts, static geometry
and current smoke. Sound variants add anonymous step and gun sectors.
The opponent's slot and poses are strictly for spectator labels. No
visibility or sound model establishes perception or communication.

For each responder, check sight to the same opponent within one second.
Line requires a sampled eye or chest lane through static walls, with
current-at-sample smoke, camera framing, scope and reported flash.
Guard additionally requires first sight strictly before the shooter's
death. Before requires it before any casualty. Concurrent requires both
teammates to see the same opponent in the same sampled frame. Wrong
tests any different opponent before the shooter falls. Specific is
Guard minus Wrong. The alternative set can have multiple candidates.
Wall requires no clear responder lane even ignoring framing at the
reading. No_smoke counts Guard if future smoke occlusion is ignored.
Check every 8 ticks from impact, 16 from the one-second reading or
32 from the two-second reading, according to available exact poses.
Half limits all to ticks 32 and 64. Stop at round end. Missing sight
does not imply absence between samples. A shot or kill may precede
the first sample. Other future events use exact event ticks.

Trade_same requires that opponent to gun-kill the shooter and then
the responder to gun-kill that opponent within 96 ticks, both within
two seconds. Early_trade, After_loss and No_screen partition such
trades by Guard, Line without Guard and no Line. No_sample flags
same-opponent trades with the shooter dead by the first sample.
Damage_same measures responder gun HP against that opponent by two
seconds. Safe requires a first shot by one second and survival to
two seconds or earlier round end. Return_safe also requires Guard
by first shot. This does not establish whom that shot targeted.
Confirmed checks recent gun HP between shooter and designated rival
in either direction within the current and previous 15 ticks.

Primary paired contrast is Guard. Repeat Pyrolusite matching at the
same shooter and clock. Forward extrapolates a half second of friendly
movement to newly shared points along shooter gaze. Other arm is not
projected to gain a point. Equal weight per mixed group. Adjusted
uses Pyrolusite's equipment, health, position, movement and existing
coverage controls. Adjusted_controls adds all five control flags.
Refit regression on 2,000 whole-series resamples for groups of at
least 140. Raw and score intervals fix fits and resample 5,000 times.
First in paired rows retains the earliest mixed clock per round.
Earlier uses previous movement, Back reverses it, Borrow_move uses
a teammate's direction, Prior rewinds shooter gaze by 0.5 s and
Borrow uses another friendly player's aim if possible. Different
controls may give different mixed groups. This is observational.

Predict Guard and consequences with Pyrolusite features. Base includes
static coverage. Forward and timing controls add one flag. Rays adds
all projected coverage features. Solo adds only responder audio to Rays,
Sound adds both players' audio, Cues adds both to Base. Fit ridge
logistic models with Tantalite's 22-step solver. Stage uses Rays to
predict Line then Guard given Line then Before or Return_safe given
Guard. For other outcomes, integrate three phases at test using
predicted probabilities of no Line, Line after shooter loss and Guard.
Actual future phases enter training only. Strict excludes both teams,
event and map. Teams allows map and Maps excludes only map. First
for scoring is first qualifying clock per round. Calls use first
crossing per round, highest forecast then lowest row. Lead is median
seconds to first sampled sight or trade on hits. Examples use one-based
slots, times in ticks at 64 Hz. Overlapping readings, secondary
comparisons and thresholds are exploratory. Offline replay only.
"""

import time
from itertools import pairwise

import numpy as np
import pandas as pd
from aragonitebank16 import window
from irokocue16 import logistic
from perception16 import frame
from pyrolusiteview16 import (
    OUT,
    Path,
    TriangleMesh,
    bootstrap,
    clear,
    clouds,
    eye,
    first,
    folds,
    load,
    logits,
    obscured,
    pairs,
    prepare,
    read,
    regression,
    rtcore_scene,
    select,
)
from scipy.special import expit

FILE = OUT / "brauniteview.csv"


def anchor(t, z):
    u, i, j = t["u"], t["i"], t["j"]
    z0 = z["x"][:, 0]
    on = z["seen"][:, 0] & frame(z0, z0[:, :, 10] > 0)[1] & (z0[:, :, 14, None] <= 0)
    assert not on[u, i].any()
    valid = on[u, j].sum(1) == 1
    foe = on[u, j].argmax(1)[valid]
    assert (foe // 5 != i[valid] // 5).all()
    return valid, foe


def targets(d, t, y, z, ds, foe):
    _, _, b, raw, fall = ds
    u, i, j = t["u"], t["i"], t["j"]
    r, tick = t["r"], t["tick"]
    n = len(u)
    ix = z["ix"][u]
    # Future spectator geometry, never exposed to the prediction inputs.
    left = b["remaining"][ix] - t["age"]
    remaining = fall[r] - tick[:, None]
    assert (remaining[np.arange(n), foe] > 0).all()
    death = np.where(remaining > 0, remaining, 10**7).min(1)
    np.testing.assert_array_equal(t["peer_loss"], remaining[np.arange(n), j])
    ticks = np.arange(8, 65, 8)
    off = t["age"][:, None] + ticks
    cols = np.searchsorted(b["off"], off)
    a, h = np.where((ticks <= left[:, None]) & (b["off"][cols] == off))
    when = ticks[h]
    pos = b["x"][ix[a], cols[a, h]]
    screen = np.empty((len(a), 10, 10), bool)
    for start in range(0, len(a), 4000):
        rows = slice(start, start + 4000)
        current = pos[rows]
        screen[rows] = frame(current, current[:, :, 10] > 0)[1] & (current[:, :, 14, None] <= 0)
    screen &= (remaining[a, :, None] > when[:, None, None]) & (remaining[a, None, :] > when[:, None, None])
    screen &= np.arange(10)[:, None] // 5 != np.arange(10) // 5
    f = d.iloc[r[a]].reset_index(drop=True)
    f["seconds"] = z["sec"][u[a]] + when / 64
    cloud = clouds(f)
    seen = np.zeros(len(a), bool)
    other = np.zeros_like(seen)
    partner = np.zeros_like(seen)
    hazy = np.zeros_like(seen)
    for name, ids in f.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        for who in (0, 1):
            viewer = i[a[ids]] if not who else j[a[ids]]
            slots, target = np.where(screen[ids, viewer])
            idx = ids[slots]
            viewer = viewer[slots]
            correct = target == foe[a[idx]]
            p = eye(pos[idx, viewer])
            q = eye(pos[idx, target])
            chest = pos[idx, target, :3].copy()
            chest[:, 2] += 45 - 14 * pos[idx, target, 11]
            physical = clear(scene, p, q) | clear(scene, p, chest)
            smoke = obscured(cloud, idx, p, chest)
            good = physical & ~smoke
            if who:
                partner[idx[good & correct]] = True
            else:
                seen[idx[good & correct]] = True
                other[idx[good & ~correct]] = True
                hazy[idx[physical & smoke & correct]] = True
        del mesh, scene, tri

    def earliest(ok):
        lag = np.full(n, 999)
        np.minimum.at(lag, a[ok], when[ok])
        return lag

    contact = earliest(seen)
    co = earliest(seen & partner)
    new = contact <= 64
    with_ally = new & (contact < t["peer_loss"])
    before = new & (contact < death)
    wrong = earliest(other)
    strict = earliest(seen & (when % 32 == 0))
    assert not (before & ~with_ally).any()
    shared = co <= 64
    assert not (shared & ~with_ally).any()
    assert ((contact[new] < t["loss"][new]) & (contact[new] < remaining[np.arange(n), foe][new])).all()
    t.update(first_death=death, line=contact, concurrent=co, blocked=~z["seen"][u, 0, i, foe], opponent=foe)
    k, e = window(raw, r, tick - 16, 144)
    _, event, src, dst, gun, kind, hp = e.T
    elapsed = event - tick[k]
    hit = (gun == 1) & (kind == 0) & (hp > 0)

    def mark(ok):
        return np.bincount(k[ok], minlength=n) > 0

    source = ((src == j[k]) & (dst == foe[k])) | ((src == foe[k]) & (dst == j[k]))
    t["confirmed"] = mark(source & hit & (elapsed <= 0))
    first_fire = t["action"]
    killed = mark((kind == 1) & (gun == 1) & (src == foe[k]) & (dst == j[k]) & (elapsed > 0))
    paid = mark((kind == 1) & (gun == 1) & (src == i[k]) & (dst == foe[k]) & (elapsed > 0))
    damage = mark(hit & (src == i[k]) & (dst == foe[k]) & (elapsed > 0))
    after = mark(hit & (src == i[k]) & (dst == foe[k]) & (elapsed >= contact[k]))
    trade = y["trade"] & killed
    assert not (trade & ~paid).any()
    across = with_ally & (contact <= first_fire) & y["safe"]
    t.update(foe_loss=remaining[np.arange(n), foe], target_kill=killed)
    first_sample = np.where(t["age"] == 0, 8, np.where(t["age"] == 64, 16, 32))
    no_frame = t["peer_loss"] <= first_sample
    t.update(no_frame=no_frame)
    assert not (no_frame & with_ally).any()
    y.update(
        no_sample=trade & no_frame,
        after_loss=trade & new & ~with_ally,
        no_screen=trade & ~new,
        no_smoke=earliest(seen | hazy) < np.minimum(t["peer_loss"], 65),
        line=new,
        guard=with_ally,
        before=before,
        concurrent=shared,
        wrong=(wrong <= 64) & (wrong < t["peer_loss"]),
        half=(strict <= 64) & (strict < t["peer_loss"]),
        wall=with_ally & t["blocked"],
        smoked=earliest(hazy) <= 64,
        return_safe=across,
        damage_same=damage,
        hit_after=with_ally & after,
        trade_same=trade,
        early_trade=trade & with_ally,
        trade_survived=trade & y["survive"],
        cover_fire=with_ally & (contact <= first_fire) & y["fire"],
    )
    print("labels", len(r), "rounds", len(np.unique(r)), {key: int(v.sum()) for key, v in y.items()}, flush=True)
    return y


def dataset():
    d, t, y, x, c, v = prepare()
    z = read()
    keep, foe = anchor(t, z)
    t, y, x, v = ({k: a[keep] for k, a in obj.items()} for obj in (t, y, x, v))
    c = c[keep]
    y = targets(d, t, y, z, load(), foe)
    # Pyrolusite active extras are two screen flags and ten sound estimates per player.
    audio = x["audio"][:, -24:]
    assert not audio[:, :2].any() and (audio[:, 12] > 0).all()
    mine, peer = audio[:, 2:12], audio[:, 14:]
    x["sound"] = np.c_[x["rays"], mine, peer]
    x["cues"] = np.c_[x["base"], mine, peer]
    x["solo"] = np.c_[x["rays"], mine]
    del x["audio"]
    return d, t, y, x, c, v


KEYS = (
    "guard",
    "before",
    "line",
    "concurrent",
    "half",
    "trade_same",
    "damage_same",
    "safe",
    "return_safe",
    "survive",
    "fire",
)
ROUTE = ("trade_same", "damage_same", "safe", "survive", "fire")


def estimate(d, t, y, x):
    group, splits = folds(d, t["r"])
    p = {s: {} for s in splits}
    clock = time.monotonic()
    state = y["line"].astype(int) + y["guard"].astype(int)
    branches = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]])
    for mode, data in x.items():
        primary = mode in ("base", "rays", "sound")
        keys = KEYS if primary else ("guard", "before", "line", "concurrent", "half")
        full = np.column_stack([y[k] for k in keys]).astype(float)
        for split, parts in splits.items():
            if split != "strict" and not primary:
                continue
            res = {}
            for a, b in parts:
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()

                def save(k, values, res=res, te=te):
                    res.setdefault(k, np.full(len(te), np.nan))[te] = values

                lhs = data[tr]
                mu = lhs.mean(0)
                sd = lhs.std(0).clip(0.05)
                v = np.c_[np.ones(len(lhs)), ((lhs - mu) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), ((data[te] - mu) / sd).clip(-5, 5)]
                beta = logits(v, full[tr], steps=22)
                direct = dict(zip(keys, expit(w @ beta).T, strict=True))
                for k, q in direct.items():
                    save(k, q)
                if mode != "rays":
                    continue

                def conditional(mask, key, v=v, w=w, tr=tr):
                    keep = mask[tr]
                    return expit(w @ logistic(v[keep], y[key][tr][keep], penalty=150))

                reach = direct["line"]
                guard = reach * conditional(y["line"], "guard")
                save("stage_guard", guard)
                save("stage_before", guard * conditional(y["guard"], "before"))
                save("stage_return_safe", guard * conditional(y["guard"], "return_safe"))
                law = np.c_[1 - reach, reach - guard, guard]
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-9)
                # Conditional outcome fits see real phases on training groups only.
                train = np.column_stack([y[k][tr] for k in ROUTE]).astype(float)
                beta = logits(np.c_[v, branches[state[tr]]], train, steps=22)[:, : len(ROUTE)]
                values = expit((w @ beta[:-2])[:, None, :] + (branches @ beta[-2:])[None, :, :])
                for k, q in zip(ROUTE, (law[:, :, None] * values).sum(1).T, strict=True):
                    save("stage_" + k, q)
            assert all(np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1 for q in res.values())
            p[split][mode] = res
            print(
                mode,
                split,
                round(time.monotonic() - clock, 1),
                round(float(((res["guard"] - y["guard"]) ** 2).mean()), 7),
                flush=True,
            )
    return p


MATCH = (
    "guard",
    "before",
    "line",
    "concurrent",
    "wrong",
    "wall",
    "half",
    "damage_same",
    "trade_same",
    "safe",
    "return_safe",
    "survive",
)


def paired(d, t, y, controls, v, rows):
    cand = pairs(t)
    outcome = {**y, "specific": y["guard"].astype(float) - y["wrong"]}
    for key, flag in v.items():
        scopes = (
            ("all", "first", "late", "moving", "confirmed", "geometry", "ct", "t") if key == "forward" else ("all",)
        )
        for name in scopes:
            keep = cand
            scope = name
            if name in ("confirmed", "geometry"):
                valid = t["confirmed" if name == "confirmed" else "blocked"]
                ok = valid[cand[0]] & valid[cand[1]]
                keep = tuple(z[ok] for z in cand)
                scope = "all"
            a, b, avg, r = select(t, keep, flag, scope)
            names = (*MATCH, "specific") if key == "forward" else ("guard", "before", "line", "wrong")
            truth = np.column_stack([outcome[k] for k in names]).astype(float)
            high = avg(truth[a])
            low = avg(truth[b])
            n = len(r)
            print("match", key, name, n, len(a), np.round([high[:, 0].mean(), low[:, 0].mean()], 4), flush=True)
            ci = bootstrap(d, r)
            diff = high - low
            meta = dict(scope=name, n=n, pairs=len(a), exposure=key)
            for q, k in enumerate(names):
                rows.append(
                    dict(
                        kind="paired",
                        target=k,
                        model="raw",
                        score=high[:, q].mean(),
                        base=low[:, q].mean(),
                        **meta,
                        **ci(diff[:, q]),
                    )
                )
            if n < 140:
                continue
            settings = {"adjusted": controls}
            if name in ("all", "first") and key == "forward":
                settings["adjusted_controls"] = np.column_stack([controls, *[a_ for k, a_ in v.items() if k != key]])
            for tag, data in settings.items():
                gain, lo, hi = regression(d, r, avg(data[a] - data[b]), diff)
                for q, k in enumerate(names):
                    rows.append(
                        dict(
                            kind="paired",
                            target=k,
                            model=tag,
                            gain=gain[q],
                            low=lo[q],
                            high=hi[q],
                            **meta,
                            series=d.series.iloc[r].nunique(),
                        )
                    )


def summaries(d, t, y, pred, rows):
    r = t["r"]
    all_ = r >= 0
    idx = first(r, t["tick"], np.zeros(len(r)), all_)
    first_clock = np.isin(t["u"], t["u"][idx])
    a, b, _, _ = select(t, pairs(t), t["enter"], "all")
    matched = np.zeros(len(r), bool)
    matched[a] = matched[b] = True
    base = dict(
        all=all_,
        first=first_clock,
        impact=t["age"] == 0,
        late=t["age"] > 0,
        confirmed=t["confirmed"],
        blocked=t["blocked"],
        matched=matched,
        step=t["step"],
        gun=t["gun"],
        quiet=~(t["step"] | t["gun"]),
        ct=t["side"] == 1,
        t=t["side"] == 0,
    )
    for name, m in base.items():
        for group, mask in dict(all=m, enter=m & t["enter"], others=m & ~t["enter"]).items():
            rows.append(
                dict(
                    kind="counts",
                    scope=name,
                    model=group,
                    n=mask.sum(),
                    rounds=len(np.unique(r[mask])),
                    **{k: v[mask].sum() for k, v in y.items()},
                )
            )
        ci = bootstrap(d, r[m])
        for s, p in pred.items():
            if s != "strict" and name not in ("all", "first"):
                continue
            for key in KEYS:
                if name not in ("all", "first") and key not in ("guard", "before"):
                    continue
                label = y[key][m]
                models = {k: q[key] for k, q in p.items() if key in q}
                refs = [("rays", "base"), ("sound", "rays")]
                stage = "stage_" + key
                if stage in p["rays"]:
                    models["stage"] = p["rays"][stage]
                    refs.append(("stage", "rays"))
                if (
                    s == "strict"
                    and key in ("guard", "before", "line")
                    and name in ("all", "first", "impact", "late", "confirmed")
                ):
                    refs += [("forward", k) for k in ("base", "back", "earlier", "borrow_move", "prior", "borrow")]
                    refs += [("rays", "forward"), ("sound", "solo"), ("sound", "cues")]
                for tag, ref in refs:
                    f = models[tag][m]
                    one = (f - label) ** 2
                    other = (models[ref][m] - label) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            target=key,
                            scope=name,
                            split=s,
                            model=tag,
                            ref=ref,
                            n=len(label),
                            score=one.mean(),
                            base=other.mean(),
                            hits=label.sum(),
                            pred=f.mean(),
                            observed=label.mean(),
                            **ci(other - one),
                        )
                    )
    assert np.array_equal(y["early_trade"].astype(int) + y["after_loss"] + y["no_screen"], y["trade_same"].astype(int))
    for nm, m in dict(
        guard=y["guard"], after=y["line"] & ~y["guard"], absent=~y["line"], before=y["before"], unobserved=t["no_frame"]
    ).items():
        rows.append(
            dict(
                kind="phase", scope=nm, n=m.sum(), rounds=len(np.unique(r[m])), **{k: v[m].sum() for k, v in y.items()}
            )
        )


def alerts(d, t, y, p, rows):
    r = t["r"]
    for key, cutoffs in (
        ("guard", (0.1, 0.15, 0.2, 0.3, 0.4)),
        ("before", (0.1, 0.15, 0.2, 0.3)),
        ("trade_same", (0.05, 0.1, 0.15)),
    ):
        for name in ("rays", "sound"):
            pred = p[name][key]
            for lo, hi in pairwise((0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 1.01)):
                m = (pred >= lo) & (pred < hi)
                if m.any():
                    rows.append(
                        dict(
                            kind="calibration",
                            scope="all",
                            split="strict",
                            model=name,
                            target=key,
                            cut=lo,
                            n=m.sum(),
                            hits=y[key][m].sum(),
                            pred=pred[m].mean(),
                            observed=y[key][m].mean(),
                        )
                    )
            for cut in cutoffs:
                idx = first(r, t["tick"], pred, pred >= cut)
                if not len(idx):
                    continue
                hits = idx[y[key][idx]]
                lead = t["line" if key != "trade_same" else "revenge"][hits] / 64
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        split="strict",
                        model=name,
                        target=key,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=pred[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        during=y["concurrent"][hits].sum(),
                        support=y["return_safe"][hits].sum(),
                        hit_same=y["damage_same"][hits].sum(),
                        trade_hits=y["trade_same"][hits].sum(),
                        too_late=(y["line"][idx] & ~y["guard"][idx]).sum(),
                    )
                )
                if (key, name, cut) != ("guard", "rays", 0.15):
                    continue
                for side in (0, 1):
                    ids = idx[t["side"][idx] == side]
                    for label, good in dict(
                        trade=y["early_trade"],
                        help=y["return_safe"] & y["hit_after"],
                        late=y["line"] & ~y["guard"],
                        miss=~y["line"],
                    ).items():
                        sub = ids[good[ids] & t["enter"][ids]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(t["line"][sub])] if label in ("trade", "help") else sub[np.argmax(pred[sub])]
                        desc = d.iloc[t["r"][a]]
                        print(
                            "example",
                            label,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if side else "T",
                            "ally,responder",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            "spectator target",
                            t["opponent"][a] % 5 + 1,
                            "p",
                            round(float(pred[a]), 4),
                            {
                                k: int(t[k][a])
                                for k in (
                                    "recent",
                                    "age",
                                    "line",
                                    "first_death",
                                    "peer_loss",
                                    "action",
                                    "concurrent",
                                    "foe_loss",
                                    "loss",
                                    "step",
                                    "gun",
                                    "confirmed",
                                )
                            },
                            "trade",
                            y["trade_same"][a],
                            "safe",
                            y["return_safe"][a],
                            flush=True,
                        )


def main():
    d, t, y, x, c, v = dataset()
    rows = []
    paired(d, t, y, c, v, rows)
    p = estimate(d, t, y, x)
    summaries(d, t, y, p, rows)
    alerts(d, t, y, p["strict"], rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "exposure", "model", "target", "split", "ref", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and split=='strict' and scope=='all' and target in ('guard','before')")[
            ["target", "model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
