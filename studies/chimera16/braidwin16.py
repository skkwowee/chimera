"""Matched direct and casualty-conditioned T win models from replay cutoffs.

Development only. Compare to strandvalue on identical phase-specific rows
and folds. Add a direct summary of ready weapons, roster strength and
objective pressure, including the player-level inputs for forecast gun
duels. All opportunity weights are fixed functions of present and recent
geometry, not learned from deaths. They indicate potential exposure.
The duels model reweights current gun direction and team inputs. The
wide model includes all 151 hazard and graph summaries from the direct
volley study. Its stronger preliminary strict score motivated the final
choice of matched design, so this comparison remains exploratory.
Postplant, use bomb position, elapsed time, current defuse state,
kit and remaining roster available at the cutoff. Straight-line arrival
ignores obstacles. Player perception and intentions remain unknown.

Strict folds exclude both teams, event and map. Other splits replicate the
previous map, team and extra comparisons. Freeze held casualty probabilities
and fit new payoff slopes using the identical direct features plus actual
losses in training only. At test integrate over all 36 counts or 1,024
rosters. Do not regress on cross-fitted predictions from held opponents.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from edgepick16 import sides
from gapfresh16 import rotate
from gaplift16 import references
from history16 import OUT, load_forecasts
from order16 import weights
from pressmatch16 import compare
from scipy.special import expit, logit
from strandcount16 import data
from strandfit16 import SPLITS, bank
from strandgrid16 import grid, targets
from strandmerge16 import calibrate
from strandvalue16 import actors, path, surface
from volleyfirst16 import features, folds
from weavefit16 import distribution
from weavegrid16 import CELL, SETS


def difference(x):
    return x[:, :5].sum(1) - x[:, 5:].sum(1)


def roles(g):
    # Situational effects of losing material near the objective or an
    # open line. Normalize by the current live roster, never a future one.
    state = g["state"].astype(float)
    sight = g["aim"]
    live = g["live"]
    hp = state[:, :, 1]
    gear = state[:, :, 3]
    armor = state[:, :, 4]
    ready = state[:, :, 6]
    sniper = state[:, :, 7]
    cover = state[:, :, 22]
    near = state[:, :, 23]
    pos = np.where(g["post"][:, None], state[:, :, 17], state[:, :, 18])
    align = g["paths"]
    risk = sight[:, :, 8] + 0.45 * align[:, :, 2] + 0.25 * sight[:, :, 6]
    fire = sight[:, :, 9] + 0.45 * align[:, :, 3] + 0.25 * sight[:, :, 7]
    exposed = risk * (1 - 0.5 * cover)
    pressure = fire * (0.35 + 0.65 * ready)
    money = gear.clip(max=1.5)
    score = (0.55 + 0.25 * hp + 0.2 * armor) * (0.55 + 0.45 * money)
    total = live.sum(1)
    edge = 4 * difference(live) / total
    main = np.stack(
        [
            np.sqrt(hp),
            score,
            ready,
            sniper,
            sniper * near,
            near * cover,
            near * (1 - hp),
            score * pos,
            pos * ready,
            pressure,
            exposed,
            risk * money,
            risk * (1 - hp),
            pressure * pos,
            exposed * pos,
            pressure * cover,
            exposed * (1 - ready),
            near * g["signals"][:, :, 0],
            near * g["signals"][:, :, 3],
            (sight[:, :, 9] - sight[:, :, 8]) * gear,
        ],
        axis=2,
    )
    gap = difference(main * live[:, :, None])
    power = difference(score * live)
    urgency = np.where(g["post"], g["age"] / 35, state[:, 0, 15])
    gears = difference(money * live)
    cont = np.c_[
        edge,
        np.tanh(edge),
        edge * abs(edge),
        4 * power / total,
        power,
        np.tanh(power),
        gears / total,
        edge * gears,
        edge * urgency,
        power * urgency,
    ]
    return np.c_[0.6 * cont, 0.34 * gap, 0.14 * gap[:, :5] * (8 / total[:, None])]


def engagements(g, r):
    # Directed edges as in volleyfirst. Pool over 25 unordered T/CT
    # matchups. Emphasize lanes both in motion and at this instant.
    slots = g["live"][r]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        z = {k: f[k] for k in ("state", "cue", "forward", "side", "valid")}
    a, b = sides(z["state"])
    c, d = sides(z["cue"])
    left, right = sides(z["forward"])
    flank, other = sides(z["side"])
    valid = sides(z["valid"])[0]
    x = features(z, dict(r=r, live=slots, peer=rotate(slots)))["full"]
    near = a[:, :, 0]
    current = np.maximum(a[:, :, 9], b[:, :, 9])
    lane = np.maximum(left[:, :, 0], right[:, :, 0])
    step = np.maximum(flank[:, :, 0], other[:, :, 0])
    aim = np.maximum(a[:, :, 2], b[:, :, 2])
    cue = np.maximum.reduce([c[:, :, 4], d[:, :, 4], c[:, :, 6], d[:, :, 6], c[:, :, 8], d[:, :, 8]])
    contact = (0.10 * near + 0.90 * current + 0.48 * lane + 0.25 * step + 0.17 * cue) * (0.35 + 0.65 * aim) * valid
    # Smoothly handle quiet rows. No pair is selected by its outcome.
    focus = contact**2
    weight = focus / (0.12 + focus.sum(1, keepdims=True))
    local = np.einsum("nlf,nl->nf", x, weight)

    def threat(s, q, v, w):
        active = 0.32 + 0.68 * s[:, :, 16]
        access = 0.18 * near + 0.82 * s[:, :, 9] + 0.40 * v[:, :, 0] + 0.22 * w[:, :, 0]
        tracking = 0.50 * s[:, :, 2] + 0.32 * s[:, :, 5] + 0.18 * s[:, :, 7]
        base = active * access * (0.13 + 0.87 * tracking)
        return np.stack(
            [
                base,
                base * (1 - s[:, :, 19]),
                base * (1 - s[:, :, 17]),
                base * s[:, :, 21],
                base * q[:, :, 6],
                base * q[:, :, 8],
                base * q[:, :, 4],
                base * s[:, :, 20],
                base * (1 - s[:, :, 10]),
                base * s[:, :, 25],
                v[:, :, 3] * active,
                w[:, :, 8],
            ],
            axis=2,
        )

    u = threat(a, c, left, flank)
    v = threat(b, d, right, other)
    top = u.max(1) - v.max(1)
    mean = u.sum(1) - v.sum(1)

    # Compare repeated chances by one shooter and coverage across targets.
    def backup(mat):
        first = mat[:, :, 0].reshape(-1, 5, 5)
        by_actor = first.max(2)
        by_target = first.max(1)
        return np.c_[
            by_actor.sum(1),
            by_target.sum(1),
            np.sort(by_actor, axis=1)[:, -2],
            np.sort(by_target, axis=1)[:, -2],
            first.sum(1).max(1),
            first.sum(2).max(1),
        ]

    lines = backup(u) - backup(v.reshape(-1, 5, 5, 12).swapaxes(1, 2).reshape(-1, 25, 12))
    # Hazard and graph controls from the direct volley comparison.
    with np.load(OUT / "volleydirect-features-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        pooled = f["x"]
    assert np.isfinite(pooled).all()
    return np.c_[0.42 * local, 0.40 * top, 0.18 * mean, 0.4 * lines], pooled


def defuse(g, r):
    # Elapsed plant time is known. A distance budget at nominal speed
    # and 5/10s defuse durations is only an approximation of CT access.
    x = g["state"][r]
    live = g["live"][r, 5:]
    near = x[:, 5:, 17]
    dist = -900 * np.log(near.clip(min=1.0e-5))
    kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[r, -1, 5:] > 0
    time = 40 - g["age"][r]
    late = np.exp(-time / 12)
    left = time[:, None] - 10 + 5 * kit - dist / 210
    able = expit((left - 1.5) / 2) * live
    reach = (near * live).max(1)
    defusing = x[:, 5:, 19] * live
    protected = g["aim"][r, 5:, 8]
    ready = x[:, 5:, 6] * live
    return np.c_[
        3 * (1 - able.max(1)),
        able.sum(1),
        late * reach * 4,
        (kit * live).any(1),
        (kit * live).sum(1),
        (kit * live * near).max(1),
        (kit * live * near).sum(1),
        late * 4,
        (late**2) * 5,
        late * 4 * (kit * live).any(1),
        defusing.max(1) * late * 4,
        (defusing * kit).max(1) * 3,
        (defusing * protected).max(1) * 3,
        ((1 - protected) * near * ready).max(1),
        (ready * near).sum(1) * late,
    ]


def design(g, z):
    r = np.flatnonzero(z["pre"])
    u = np.flatnonzero(~z["pre"])
    np.testing.assert_array_equal(g["post"], ~z["pre"])
    base = roles(g)
    hot, pooled = engagements(g, r)
    post = defuse(g, u)
    n = len(g["post"])

    def fill(i, x):
        p = np.zeros((n, x.shape[1]))
        p[i] = x
        assert np.isfinite(p).all()
        return p

    post = fill(u, np.c_[z["rich"][u], base[u], post])
    enhanced = fill(r, np.c_[z["line"][r], base[r], hot])
    print("shapes", enhanced.shape, post.shape, pooled.shape, flush=True)
    # The wide comparator adds the complete pooled firearm hazard and
    # graph design, using fixed scaling to avoid conditioning on held rows.
    wide = fill(r, np.c_[z["line"][r], 0.18 * pooled])
    return dict(z, line=wide, rich=post, duels=enhanced)


def run(d, z, g, n, split):
    r = np.arange(len(d))
    use, groups = folds(d, r, n, split)
    with np.load(path(split)) as f:
        old = {k: f[k] for k in ("direct", "count", "linked")}
        held = f["held"]
        np.testing.assert_array_equal(f["use"], use)
    fit = bank(split)
    np.testing.assert_array_equal(fit["use"], use)
    identity = actors(g)
    loss = targets() > 0
    out = {k: np.zeros(len(d)) for k in ("duels", "wide", "count_wide", "linked_wide")}
    seen = np.zeros(len(d), bool)
    for step, (tr, te) in enumerate(groups):
        assert not seen[te].any()
        seen[te] = True
        for pre in (True, False):
            mask = z["pre"] == pre
            a, b = tr & mask, te & mask
            if not b.any():
                continue
            x = z["line"] if pre else z["rich"]
            out["wide"][b] = fitlog(x[a], z["win"][a]).predict_proba(x[b])[:, 1]
            if pre:
                duels = z["duels"]
                out["duels"][b] = fitlog(duels[a], z["win"][a]).predict_proba(duels[b])[:, 1]
            else:
                out["duels"][b] = out["wide"][b]
            value = surface(z, identity, loss, a, b, pre, False)
            out["count_wide"][b] = (held[b] * value).sum(1)
            logits, price = surface(z, identity, loss, a, b, pre, True)
            idx = np.flatnonzero(b)
            for start in range(0, len(idx), 384):
                j = slice(start, start + 384)
                u = idx[j]
                raw = distribution(fit["joint"][u], fit["terms"][u], g["live"][u])
                mass = calibrate(raw, held[u])
                prob = expit(logits[j][:, CELL] + price[j] @ SETS.T)
                out["linked_wide"][u] = (mass * prob).sum(1)
        if step % 15 == 0:
            print(split, step, seen.sum(), flush=True)
    np.testing.assert_array_equal(use, seen)
    out.update(old)
    for k, p in out.items():
        assert ((p[use] > 0) & (p[use] < 1)).all()
        print(split, k, np.average((p[use] - z["win"][use]) ** 2, weights=weights(d.iloc[use])), flush=True)
    return use, out


def update(base, new, old):
    # Freeze benchmark endpoints at zero or one as in strandvalue.
    q = base.copy()
    m = (base > 0) & (base < 1)
    q[m] = expit(logit(base[m]) + 0.5 * (logit(new[m]) - logit(old[m])))
    return q


def score(d, z, g, split, use, out):
    frame = d.iloc[use].reset_index(drop=True)
    p = {k: v[use] for k, v in out.items()}
    p["blend"] = update(p["wide"], p["linked_wide"], p["wide"])
    p["old_blend"] = update(p["wide"], p["linked"], p["wide"])
    y = frame.win.to_numpy(float)
    masks = dict(all=np.ones(len(y), bool))
    if split == "strict":
        masks.update(
            pre=z["pre"][use],
            post=~z["pre"][use],
            quiet_hidden=g["quiet"][use] & g["hidden"][use],
            open_line=~g["hidden"][use],
        )
    rows = []
    main = [
        ("direct", "duels"),
        ("direct", "wide"),
        ("duels", "wide"),
        ("duels", "linked"),
        ("wide", "count"),
        ("wide", "linked"),
        ("wide", "count_wide"),
        ("wide", "linked_wide"),
        ("count_wide", "linked_wide"),
        ("linked", "linked_wide"),
        ("count", "count_wide"),
        ("wide", "blend"),
        ("wide", "old_blend"),
        ("linked_wide", "blend"),
    ]
    brief = [
        ("direct", "wide"),
        ("wide", "linked"),
        ("wide", "linked_wide"),
        ("count_wide", "linked_wide"),
        ("wide", "blend"),
    ]
    for scope, m in masks.items():
        fr = frame[m]
        w = weights(fr)
        for old, new in main if scope in ("all", "pre", "post") else brief:
            if scope == "post" and "duels" in (old, new):
                continue
            a, b = p[old][m], p[new][m]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    ref=old,
                    model=new,
                    mean=w @ b,
                    movement=w @ abs(b - a),
                    **compare(fr, y[m], a, b, w),
                )
            )
    if split in ("teams", "maps"):
        w = weights(frame)
        for key, prior in references(split, y, w).items():
            shifts = {
                "base": prior,
                "direct_gain": update(prior, p["wide"], p["direct"]),
                "old_gain": update(prior, p["linked"], p["direct"]),
                "count_gain": update(prior, p["count_wide"], p["wide"]),
                "linked_gain": update(prior, p["linked_wide"], p["wide"]),
                "total_gain": update(prior, p["linked_wide"], p["direct"]),
            }
            for old, new in [("base", k) for k in shifts if k != "base"] + [("direct_gain", "total_gain")]:
                a, b = shifts[old], shifts[new]
                rows.append(
                    dict(
                        split=split,
                        scope=key,
                        ref=old,
                        model=new,
                        mean=w @ b,
                        movement=w @ abs(b - a),
                        **compare(frame, y, a, b, w),
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    d, base = data()
    g = grid()
    z = design(g, base)
    n = len(load_forecasts()[0])
    rows = []
    for split in SPLITS:
        use, p = run(d, z, g, n, split)
        rows.extend(score(d, z, g, split, use, p))
        df = pd.DataFrame(rows)
        show = df.query("split==@split and scope=='all' and ref in ['direct','wide']")
        print(
            show[["model", "ref", "base", "brier", "gain", "series_low", "series_high"]]
            .round(7)
            .to_string(index=False),
            flush=True,
        )
    target = "/tmp/ch16-ref-braidwin.csv" if args.reference else OUT / "braidwin.csv"
    df.to_csv(target, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
