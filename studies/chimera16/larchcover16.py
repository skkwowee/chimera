"""Injury support, spectator evidence through +250 ms in development only.

A shot by A wounds opponent V at tick zero. J, a living teammate of A,
has neither fired nor taken opposing gun damage in ticks -31..+16. Both
J and V still live in a preplant round at +16. The claim under test is
whether observing J turn predicts a gun hit on V during ticks 17..128
when J had no clear line to V at -32, 0 or +16. Blocked means static
mesh or estimated smoke across the line, regardless of FOV or blindness.
The stricter screen checks -16 and +8 as well. Nothing guarantees a
continuous occlusion between samples. All rounds stop at their actual end.

Gun and step refer to V's recorded discharges and player_sound step
messages in -31..0. Gun takes precedence. Quiet means no such message
by V. The shooter and others can still make noise. Near uses straight
XYZ distance below 1100 at tick zero. It does not establish audibility
or isolate hearing. This is a follow-up to a development subgroup finding.

For 'prior' only, replay keelcover predictions on its original blocked
at -32 and 0 subset, including silent bins from two demos missing audio.
All refits exclude those demos and train only on blocked rows at all
distances. Strict folds exclude both teams, event and map. Errors weight
series equally, then rounds and rows. Move updates both positions using
J's heading frozen at injury. Turn adds J's actual 16-tick change,
lag applies the preceding 16 ticks of turn, swap uses a cyclic eligible
teammate's turn where possible and reverse negates the turn. Survive
requires J alive through +128 or round end, safe also requires J hits V.
Delayed requires 32 ticks of lead. Calls pick the highest probability
at the first qualifying tick per round with ties by J slot.

Balance rows compare each cue to quiet using logistic overlap weights
on map, side, range, prior angles, shooter distance and movement of both
players through +16. This conditions on realized motion. Turn is the
reduction in error toward V with positions fixed at the interval start.
Beyond_pre subtracts the prior 16-tick change. Specific subtracts the
change toward A. Divergent requires at least 30 degrees between A and V
at J. Isolated excludes a later shot by V through +16 or another player
on V's team firing during -31..16. Bootstrap intervals resample series
with weights and forecasts fixed. No correction for multiple tests.
These estimates do not identify causal effects of sound.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from exactbridge16 import partners
from havenbomb16 import logistic
from history16 import OUT, development
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from recoverfield16 import rays
from refugegrid16 import read as wounds
from scipy.special import expit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def load(d):
    z = read()
    w = wounds()
    with np.load(OUT / "keelcover-reply-local.npz") as f:
        q = dict(f)
    q["Y"] = q["Y"].astype(bool)

    def index(x):
        return pd.MultiIndex.from_arrays([x[k] for k in ("r", "tick", "i", "j")])

    take = index(w).get_indexer(index(z))
    assert (take >= 0).all()
    i, j, v, a, r, peer = [q[k] for k in ["i", "j", "v", "owner", "r", "peer"]]
    for x, t in ((z["r"][i], r), (z["j"][i], v), (z["i"][i], a), (z["tick"][i] + 16, q["tick"])):
        np.testing.assert_array_equal(x, t)
    rows, ix = np.unique(i, return_inverse=True)
    ix = ix.ravel()
    use = take[rows]

    def pose(t):
        return w["x"][use, np.flatnonzero(w["off"] == t).item()]

    pre, before, start, mid, end = [pose(k) for k in [-32, -16, 0, 8, 16]]
    np.testing.assert_array_equal(start, z["x"][rows, -1])
    frame = d.iloc[z["r"][rows]].reset_index(drop=True)
    time = (z["tick"][rows] - z["start"][rows]) / 64
    old = z["wall"][i, :, j, v] & ~z["screen"][i, :, j, v]
    physical = z["wall"][i, :, j, v].any(1)
    clear, screen = rays(
        pd.concat([frame] * 3, ignore_index=True),
        np.concatenate([end, before, mid]),
        np.concatenate([time + 0.25, time - 0.25, time + 0.125]),
    )
    wall, wall1, wall2 = clear.reshape(3, len(rows), 10, 10)[:, ix, j, v]
    smoke, smoke1, smoke2 = screen.reshape(3, len(rows), 10, 10)[:, ix, j, v]
    hidden = ~old.any(1)
    blocked = hidden & (~wall | smoke)
    strict = blocked & (~wall1 | smoke1) & (~wall2 | smoke2)
    solid = ~(physical | wall | wall1 | wall2)
    active = z["emit"][i, 1, v]
    gun = active[:, 0] > 0
    foot = (active[:, 1] > 0) & ~gun
    quiet = ~(gun | foot)
    gap = norm(start[ix, j, :3] - start[ix, v, :3])
    near = gap < 1100
    new = np.zeros(len(rows), bool)
    last = np.full(len(rows), -999)
    recent_foe = np.zeros(len(rows), bool)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    for k, anchor in enumerate(rows):
        rnd = z["r"][anchor]
        low, high = np.searchsorted(ev[:, 0], [rnd, rnd + 1])
        _, t, s, _, isgun, kind, _ = ev[low:high].T
        dt = t - z["tick"][anchor]
        shot = (kind == 2) & (isgun == 1) & (s >= 0)
        src = s == z["j"][anchor]
        new[k] = np.any(shot & src & (dt > 0) & (dt <= 16))
        recent_foe[k] = np.any(shot & ~src & (s // 5 == z["j"][anchor] // 5) & (dt >= -31) & (dt <= 16))
        last[k] = dt[(kind == 3) & src & (dt >= -31) & (dt <= 0)].max(initial=-999)
    when = last[ix]
    assert (when[foot] >= -31).all()
    alpha = ((when + 32) / 32).clip(0, 1)[:, None]
    relative = (1 - alpha) * (pre[ix, j, :3] - pre[ix, v, :3]) + alpha * (start[ix, j, :3] - start[ix, v, :3])
    at_step = norm(relative)
    available = np.load(OUT / "demosound-local.npz")["available"][r]
    assert not foot[~available].any()
    print("missing sound", (~available).sum(), flush=True)

    def angle(x):
        return degrees(x)[ix, j, v]

    init = angle(start)
    oldangle = angle(before)
    current = angle(end)
    aim = np.exp(-init / 18)
    e = end[ix, j, :3] - start[ix, j, :3]
    t = end[ix, v, :3] - start[ix, v, :3]
    p = start[ix, j, :3] - before[ix, j, :3]
    b = start[ix, v, :3] - before[ix, v, :3]
    vec = start[ix, v, :3] - start[ix, j, :3]
    along = vec / gap[:, None].clip(min=1)

    def motion(change):
        signed = (change * along).sum(1)
        return [norm(change) / 64, signed / 64, norm(change[:, :2]) / 64, change[:, 2] / 32, norm(change) < 5]

    later = norm(end[ix, j, :3] - end[ix, v, :3])
    close = np.exp(-later / 750)
    delta = np.linalg.norm(start[ix, j, :3] - start[ix, a, :3], axis=1)
    fixed = end.copy()
    fixed[ix, j, 3:5] = start[ix, j, 3:5]
    stay = np.exp(-angle(fixed) / 18)
    live = end[:, :, 5] > 0
    base = [
        time[ix],
        a < 5,
        gap / 1100,
        later / 1100,
        close,
        delta / 1100,
        np.exp(-delta / 800),
        oldangle / 90,
        init / 90,
        aim,
        aim * close,
        stay,
        stay * close,
        aim - np.exp(-oldangle / 18),
        end[ix, j, 5] / 100,
        end[ix, v, 5] / 100,
        end[ix, j, 7] / 5000,
        end[ix, v, 7] / 5000,
        end[ix, j, 8].clip(0, 30),
        end[ix, j, 9],
        end[ix, j, 11],
        end[ix, v, 11],
        live[ix, a],
        live[ix, :5].sum(1),
        live[ix, 5:].sum(1),
        peer != j,
        new[ix],
        recent_foe[ix],
        gun,
        foot,
        gun * close,
        foot * close,
        z["emit"][i, 1, j, 1] > 0,
        z["emit"][i, 0, v, 1] > 0,
        z["emit"][i, 0, v, 0] > 0,
        end[ix, j, 14] > 0,
        smoke,
        smoke1,
        smoke2,
        *motion(p),
        *motion(b),
        *motion(e),
        *motion(t),
    ]
    X = {"move": np.column_stack(base)}

    def change(x, y, k):
        return (x[ix, k, 3:5] - y[ix, k, 3:5] + 180) % 360 - 180

    actual = change(end, start, j)
    frozen = before.copy()
    frozen[ix, j, 3:5] = start[ix, j, 3:5]
    pre_gain = oldangle - angle(frozen)
    friend = degrees(start)[ix, j, a]
    vec_a = start[ix, a, :3] - start[ix, j, :3]
    separated = (vec_a * along).sum(1) / norm(vec_a).clip(min=1) <= np.cos(np.deg2rad(30))
    gain = {}
    for key, rotation in [
        ("turn", actual),
        ("swap", change(end, start, peer)),
        ("lag", change(start, before, j)),
        ("reverse", -actual),
    ]:
        static = start.copy()
        static[ix, j, 3:5] += rotation
        updated = end.copy()
        updated[ix, j, 3:5] = static[ix, j, 3:5]
        after = np.exp(-angle(updated) / 18)
        improvement = np.exp(-angle(static) / 18) - aim
        if key == "turn":
            friendly = friend - degrees(static)[ix, j, a]
            np.testing.assert_allclose(after, np.exp(-current / 18), atol=4e-5)
        gain[key] = init - angle(static)
        X[key] = np.c_[
            X["move"], after, after * close, improvement, improvement * close, np.abs(improvement), norm(rotation) / 90
        ]
    m = dict(
        pre_gain=pre_gain,
        friendly=friendly,
        separate=separated,
        i=i,
        r=r,
        j=j,
        v=v,
        a=a,
        gap=gap,
        at_step=at_step,
        age=-when,
        available=available,
        blocked=blocked,
        hidden=hidden,
        strict=strict,
        solid=solid,
        near=near,
        gun=gun,
        step=foot,
        quiet=quiet,
        new=new[ix],
        other=recent_foe[ix],
        multi=peer != j,
        movement=norm(b),
        helper_motion=norm(p),
        approach=(p * along).sum(1),
        speed=norm(e),
        enemy_speed=norm(t),
        shooter_gap=delta,
        before=oldangle,
        initial=init,
        current=current,
        gain=gain,
        tick=q["tick"],
        fire=q["fire"],
        hurt=q["hurt"],
        loss=q["loss"],
    )
    y = dict(
        fire=q["Y"][:, 0],
        hit=q["Y"][:, 2],
        kill=q["Y"][:, 3],
        survive=z["died"][i, j] > 128,
        safe=q["Y"][:, 2] & (z["died"][i, j] > 128),
        delayed=q["Y"][:, 2] & (q["hurt"] >= 48),
    )
    assert np.all(np.isfinite(X["turn"]))
    return X, m, y, q


def overlap(d, m, y, p, rows):
    # Compare to silent victims of an otherwise observed injury. This is a
    # descriptive balancing exercise with all forecasts held fixed.
    frame = d.iloc[m["r"]].reset_index(drop=True)
    gain = m["gain"]["turn"]
    prior = m["pre_gain"]
    improvement = (p["move"]["hit"] - y["hit"]) ** 2 - (p["turn"]["hit"] - y["hit"]) ** 2
    fields = dict(
        degrees=gain,
        specific=gain - m["friendly"],
        pre_degrees=prior,
        beyond_pre=gain - prior,
        large_turn=(gain > 10),
        hit_rate=y["hit"],
        forecast_gain=improvement,
    )
    for name in ("gun", "step"):
        for scope in ("blocked", "strict", "isolated", "divergent"):
            ix = groups(m, name)[scope] | groups(m, "quiet")[scope]
            f = frame[ix].reset_index(drop=True)
            flag = m[name][ix]
            blocks = np.column_stack(
                [
                    m[key][ix]
                    for key in (
                        "gap",
                        "initial",
                        "before",
                        "shooter_gap",
                        "movement",
                        "helper_motion",
                        "approach",
                        "speed",
                        "enemy_speed",
                    )
                ]
            ).astype(float)
            h = np.c_[
                blocks,
                blocks**2,
                np.exp(-blocks[:, 1] / 18),
                m["a"][ix] < 5,
                m["multi"][ix],
                m["solid"][ix],
                pd.get_dummies(f["map"]).to_numpy(float),
            ]
            h = (h - h.mean(0)) / h.std(0).clip(min=0.001)
            h = h.clip(-6, 6)
            logit = intercept(h)
            e = expit(logit @ fit(logit, flag.astype(float), 2))
            t = flag * (1 - e)
            control = (~flag) * e
            smd = np.max(np.abs((t / t.sum() - control / control.sum()) @ h))

            def ess(w):
                return w.sum() ** 2 / (w @ w)

            group = pd.factorize(f.series)[0]
            n = group.max() + 1
            draw = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)

            def stats(v, w, c=group, draw=draw):
                mass = np.bincount(c, w)
                val = np.bincount(c, w * v)
                return val.sum() / mass.sum(), (draw @ val) / (draw @ mass)

            for endpoint, vec in fields.items():
                left, l = stats(vec[ix], t)
                right, r = stats(vec[ix], control)
                lo, hi = np.quantile(l - r, [0.025, 0.975])
                rows.append(
                    dict(
                        task="balance_" + endpoint,
                        cue=name,
                        scope=scope,
                        n=flag.sum(),
                        n_quiet=(~flag).sum(),
                        effective=ess(t),
                        effective_quiet=ess(control),
                        max_imbalance=smd,
                        observed=left,
                        quiet=right,
                        difference=left - right,
                        low=lo,
                        high=hi,
                    )
                )


def regress(d, X, m, y):
    sel = m["available"] & m["blocked"]
    Y = np.column_stack(list(y.values())).astype(float)
    out = {key: np.zeros(Y.shape) for key in X}
    for n, (tr, te) in enumerate(partners(d, m["r"], 0, "both", True)):
        train = tr & sel
        test = te & sel
        if not test.any():
            continue
        for key, x in X.items():
            out[key][test] = logistic(x[train], Y[train], x[test])
        if n % 20 == 0:
            print("refit", n, flush=True)
    return {key: dict(zip(y, score.T, strict=True)) for key, score in out.items()}


def groups(m, source):
    raw = m["near"] & m[source]
    ready = raw & m["available"]
    focus = ready & m["blocked"]
    initial = np.zeros_like(focus)
    sel = first(focus, m["r"], m["tick"])
    initial[np.isin(m["i"], m["i"][sel])] = True
    no_gun = ~m["new"] & ~m["other"]
    result = dict(
        divergent=focus & m["separate"],
        prior=raw & m["hidden"],
        blocked=focus,
        first=focus & initial,
        strict=ready & m["strict"],
        solid=ready & m["solid"],
        multiple=focus & m["multi"],
        no_later_gun=focus & ~m["new"],
        isolated=focus & no_gun,
        near700=focus & (m["gap"] < 700),
        band=focus & (m["gap"] >= 700),
        outside=m[source] & m["available"] & m["blocked"] & (m["gap"] >= 1100) & (m["gap"] < 1500),
    )
    if source == "step":
        result["at_step"] = m["available"] & m[source] & m["blocked"] & (m["at_step"] < 1100)
        result["before16"] = focus & (m["age"] >= 16)
    return result


def score(d, m, y, q, p, rows):
    frame = d.iloc[m["r"]].reset_index(drop=True)
    for source in ["gun", "step", "quiet"]:
        for scope, take in groups(m, source).items():
            f = frame[take]
            w = weights(f)
            rows.append(
                dict(
                    task="audit",
                    cue=source,
                    scope=scope,
                    n=len(f),
                    rounds=len(np.unique(m["r"][take])),
                    missing=(~m["available"][take]).sum(),
                    recent=m["new"][take].sum(),
                    **{key: val[take].sum() for key, val in y.items()},
                    turn=m["gain"]["turn"][take].mean(),
                    lag=m["gain"]["lag"][take].mean(),
                    turn10=(m["gain"]["turn"][take] > 10).sum(),
                )
            )
            pred = {k: dict(hit=q[k][:, 2]) for k in ["turn", "base", "swap", "lag"]} if scope == "prior" else p
            for task in y:
                if task != "hit" and scope not in ("blocked", "strict", "isolated"):
                    continue
                for ref in pred:
                    if ref == "turn":
                        continue
                    if task not in ("hit", "fire", "kill", "delayed") and ref != "move":
                        continue
                    if scope not in ("blocked", "strict", "prior", "multiple") and ref != "move":
                        continue
                    a = pred[ref][task][take]
                    b = pred["turn"][task][take]
                    obs = y[task][take]
                    old = (a - obs) ** 2
                    new = (b - obs) ** 2
                    ci = compare(f, old - new, w)
                    rows.append(
                        dict(
                            task=task,
                            cue=source,
                            scope=scope,
                            n=len(f),
                            ref=ref,
                            base=w @ old,
                            brier=w @ new,
                            gain=w @ (old - new),
                            low=ci["series_low"],
                            high=ci["series_high"],
                            rate=w @ obs,
                            forecast=w @ b,
                            series=ci["series_n"],
                            omit=ci["series_omit_min"],
                        )
                    )
        sel = groups(m, source)["blocked"]
        for key in ("move", "turn"):
            prob = p[key]["hit"]
            for threshold in (0.10, 0.20, 0.30):
                idx = np.flatnonzero(sel & (prob >= threshold))
                order = idx[np.lexsort((m["j"][idx], -prob[idx], m["tick"][idx]))]
                ix = order[np.unique(m["r"][order], return_index=True)[1]]
                if not len(ix):
                    continue
                hit = y["hit"][ix]
                lead = m["hurt"][ix][hit] - 16
                rows.append(
                    dict(
                        task="call",
                        scope="blocked",
                        cue=source,
                        n=len(ix),
                        ref=key,
                        threshold=threshold,
                        rate=hit.mean(),
                        hit=hit.sum(),
                        miss=(~hit).sum(),
                        forecast=prob[ix].mean(),
                        half=(lead >= 32).sum(),
                        one=(lead >= 64).sum(),
                        median=np.median(lead) / 64 if hit.any() else np.nan,
                    )
                )
                if key == "turn" and threshold == 0.1:
                    examples = ix[
                        hit & (m["hurt"][ix] >= 48) & (m["gain"]["turn"][ix] > 10) & ~m["new"][ix] & m["solid"][ix]
                    ]
                    for j in examples[:2]:
                        print(
                            "example",
                            source,
                            frame.loc[j, ["series", "demo", "round"]].to_dict(),
                            {
                                k: m[k][j].item()
                                for k in [
                                    "r",
                                    "tick",
                                    "a",
                                    "v",
                                    "j",
                                    "initial",
                                    "current",
                                    "gap",
                                    "age",
                                    "at_step",
                                    "fire",
                                    "hurt",
                                    "loss",
                                ]
                            },
                            prob[j],
                            p["move"]["hit"][j],
                        )


def main():
    d = development()[0]
    X, m, y, q = load(d)
    rows = []
    p = regress(d, X, m, y)
    score(d, m, y, q, p, rows)
    overlap(d, m, y, p, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "larchcover.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.task == "hit") & table.scope.isin(["prior", "blocked", "strict"]),
            ["cue", "scope", "n", "ref", "base", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
