"""Allocation of the next casualty and loss of replaceable site positions.

Compare on regular development preplant clocks only. Refit the choice of
victim given a possible first gun killer, allowing every surviving opponent.
Train on unique first gun eliminations in 1..320 ticks. Ties share the
no-unique-kill outcome. Use held Umber timing and North actor probabilities
to integrate over all possible killers at inference. Do not condition any
winner score or selection rule on a realized shot or later movement.

Static uses distance, aim, readiness, contact and site state. Project
adds quarter- and half-second openings using the last eighth-second of
motion and a wall, smoke and flash proxy. Back reverses both players.
Cover includes whether another living teammate can cover the same
attacker. Tilt applies half the fitted log shift to held prior victim
shares, preserving each attacker's mass. Loss estimates the signed
site access removed with the first victim, freezing other players.
It is a replay diagnostic. No future player positions enter the label.

Separately revisit the round forecast. Bold keeps prior victim shares.
For each player D is the held probability of taking the first death,
plus the strongest projected incoming alignment minus its reversed
counterpart. These last two quantities are readiness-weighted geometric
scores, so D can be negative and is not a probability. H is the highest
current or projected incoming alignment against a different living
teammate. Multiply site access by .0225 D, and its latest one-second
change by .12 (D + H). Subtract T terms from and add CT terms to the
Zephyrblend double forecast. Skip the same in-zone idle input cases as
Wake, and clip to the original 15-second resolution bounds. Access is
exp(-route/850) plus any lead over the next closest teammate. The site
near C4 counts fully and the other site half. If C4 is unheld use team
proximity. Hold site identity and living roster fixed when measuring change.

The active models were chosen after exploring 335 closely related
adjustments, including role swaps and rates on these development folds.
The reported controls retain the same price scales. Intervals resample
series and omit model fitting and selection uncertainty. The panels
overlap. No awareness, intentions or causal effects are inferred.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS, I, J
from larchearly16 import LINK
from order16 import weights
from tarnearly16 import compare
from zephyrflow16 import calibrate

REV = 5 * J + I % 5
SIDE = np.arange(10) // 5
SIGN = 2 * SIDE - 1
OTHER = (SIDE[:, None] == SIDE) & ~np.eye(10, dtype=bool)


def backup(x):
    return np.where(OTHER, x[:, None, :], 0).max(2)


def most(x):
    return x.reshape(len(x), 10, 5).max(2)


def team(x, live):
    total = x.reshape(len(x), 2, 5).sum(2)
    count = live.reshape(len(x), 2, 5).sum(2)
    return (total / count.clip(1))[:, SIDE] * live


def load(name, r, *keys):
    with np.load(OUT / f"{name}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        return tuple(f[k] for k in keys)


def read():
    with np.load(FILE) as f:
        r = f["r"]
        pos = f["pos"][:, 0]
        base = f["base"]
        cue = f["cue"]
        site = f["site"]
        valid = f["valid"]
        forward = f["front"]
        back = f["back"]
        folds = {s: (f[s + "_train"], f[s + "_test"]) for s in SPLITS}
    live = most(valid)
    np.testing.assert_array_equal(valid, live[:, I] & live[:, J])
    (focus,) = load("oakgrid", r, "focus")
    (route,) = load("wakeroute", r, "dist")
    (fan,) = load("umberline", r, "probe")
    n = len(r)
    row = np.arange(n)

    def exposure(t, k=focus):
        area = np.exp(-route[:, :, t] / 850) * live[:, None]
        a, b = area[row, k], area[row, 1 - k]
        presence = a + 0.5 * b
        depth = (a - backup(a)).clip(0) + 0.5 * (b - backup(b)).clip(0)
        return presence, depth, presence + depth

    area, depth, access = exposure(-1)
    move = access - exposure(-3)[2]
    old = exposure(-3)[2] - exposure(-5)[2]
    swap = exposure(-1, 1 - focus)[2]
    # Packed order [shooter, five candidate victims]. Reverse edges
    # exchange these positions for a potential answering shot.
    ready = base[:, :, 16]
    angle = base[:, :, 2]
    clear = base[:, :, 9]
    now = clear * ready * angle
    fanx = fan[:, :, 15].clip(0, 1)

    def line(t):
        fraction = np.maximum(t[:, :, 0], t[:, :, 1])
        weight = fraction * angle * ready
        return weight

    cross = line(forward)
    opposite = line(back)

    # An ally C of B also has to cover A. Exclude B's own answering
    # shot when evaluating backup; surviving opponents of A only.
    def support(x):
        y = x[:, REV].reshape(n, 10, 5)
        return np.where(~np.eye(5, dtype=bool), y[:, :, None, :], 0).max(3).reshape(n, 50)

    baseline = np.stack(
        [base[:, :, k] for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 21, 23, 25)]
        + [cue[:, :, k] for k in (1, 4, 7, 8)]
        + [site[:, :, 1], site[:, :, 3]],
        2,
    )

    def path(v, x):
        exposed = np.maximum(v[:, :, 0], v[:, :, 1])
        return np.stack(
            [
                v[:, :, 0],
                v[:, :, 1],
                v[:, :, 2],
                v[:, :, 3],
                x,
                x[:, REV],
                exposed * (1 - clear),
                exposed * base[:, :, 0],
            ],
            2,
        )

    def attachment(x):
        return np.stack(
            [
                x * area[:, J],
                x * move[:, J],
                x * depth[:, J],
                x * support(x),
                x * support(np.maximum(x, now)),
                x[:, REV] * angle,
                x * base[:, :, 19],
            ],
            2,
        )

    terms = dict(static=baseline, front=path(forward, cross), back=path(back, opposite), extra=attachment(cross))
    return dict(
        contact=cue[:, :, 6],
        firing=cue[:, :, 0],
        r=r,
        pos=pos,
        folds=folds,
        terms=terms,
        live=live,
        valid=valid,
        depth=depth,
        focus=focus,
        area=area,
        access=access,
        move=move,
        old=old,
        swap=swap,
        now=now,
        cross=cross,
        opposite=opposite,
        fan=fanx,
        ready=ready,
        clear=clear,
        peer=np.where(live, rotate(live), np.arange(10)),
    )


def softmax(z, mask):
    raw = np.exp((z - np.where(mask, z, -1e10).max(-1, keepdims=True)).clip(-50, 0)) * mask
    return raw / raw.sum(-1, keepdims=True).clip(min=1.0e-20)


def fit(x, y, mask):
    n, m, d = x.shape
    flat = x.reshape(-1, d)
    goal = x[np.arange(n), y].sum(0)
    reg = 8.0
    w = np.zeros(d)
    for _ in range(18):
        p = softmax(x @ w, mask)
        total = np.einsum("ij,ijk->ik", p, x)
        grad = total.sum(0) - goal + reg * w
        hess = flat.T @ (flat * p.reshape(-1, 1)) - total.T @ total
        hess.flat[:: d + 1] += reg
        step = np.linalg.solve(hess, grad)
        w -= step / max(1.0, abs(step).max() / 2.0)
        if abs(step).max() < 1.0e-6:
            return w
    raise ValueError("conditional fit failed")


def allocate(z, s, ix):
    r = z["r"][ix]
    n = len(r)
    (first,) = load(f"umbereval-{s}", r, "first")
    (north,) = load(f"northprior-{s}", r, "edge_blend")
    first = first.reshape(n, 2, 2, 50).sum(2)
    raw = north / north.sum(2, keepdims=True).clip(1.0e-30) * first.sum(2, keepdims=True)
    prior = raw.sum(1).reshape(n, 10, 5).astype(float)
    mass = prior.sum(2, keepdims=True)
    assert (mass.sum(1) <= 1.00001).all()
    pred = {"prior": prior, "umber": first.sum(1).reshape(n, 10, 5)}
    pos = z["pos"]
    index = np.flatnonzero(pos < 50)
    a = pos[index] // 5
    y = pos[index] % 5
    valid = z["valid"].reshape(-1, 10, 5)
    fitmask = valid[index, a]
    assert fitmask[np.arange(len(index)), y].all()
    row = np.arange(len(z["r"]))
    train, test = z["folds"][s]
    terms = z["terms"]
    for name, keys in dict(
        static=("static",), project=("static", "front"), back=("static", "back"), cover=("static", "front", "extra")
    ).items():
        matrix = np.concatenate([terms[k] for k in keys], 2).reshape(len(row), 10, 5, -1)
        x = matrix[index, a].astype(float)
        score = np.zeros(valid.shape)
        for ia, ib in zip(train, test, strict=True):
            subset = ia[index]
            w = fit(x[subset], y[subset], fitmask[subset])
            score[ib] = matrix[ib] @ w
        pred[name] = softmax(score[ix], valid[ix]) * mass
    prior_cond = prior / mass.clip(min=1.0e-20)
    for key in ("project", "back", "cover"):
        log = np.log(pred[key].clip(min=1.0e-20)) - np.log(pred["static"].clip(min=1.0e-20))
        pred["tilt_" + key] = softmax(np.log(prior_cond.clip(min=1.0e-20)) + 0.5 * log, valid[ix]) * mass
    return {k: v.reshape(n, 50) for k, v in pred.items()}


def tactical(z, s, ix, law):
    r = z["r"][ix]
    n = len(r)
    row = np.arange(n)
    live, access, depth, move, old, peer = (z[k][ix] for k in ("live", "access", "depth", "move", "old", "peer"))
    area, ray, back, visible, fan = (z[k][ix] for k in ("area", "cross", "opposite", "now", "fan"))
    disabled, focus, change = load(f"yarnflow-{s}-factors", r, "disabled", "focus", "advance")
    np.testing.assert_array_equal(focus, z["focus"][ix])
    np.testing.assert_allclose(change, move * SIGN, atol=1.0e-6)

    def swap(x):
        return x[row[:, None], peer]

    def incoming(x):
        return most(x[:, REV])

    def victim(x):
        return x[:, REV].reshape(n, 10, 5).sum(2)

    coef = SIGN * (~disabled)[:, None]
    see = incoming(visible)
    exposure = incoming(ray)
    opposite = incoming(back)
    current = np.maximum(exposure, see)
    ally = backup(current) * live
    risk = victim(law["prior"])
    directional = exposure - opposite
    total = risk + directional
    out = {}

    def price(name, q=total, other=ally, area=access, pace=move, a=0.0225, m=0.12):
        terms = coef * (q * a * area + (q + other) * m * pace)
        assert not terms[~live].any()
        out[name] = terms.sum(1)
        return terms

    raw = price("bold")
    price("blend_full", a=0.015, m=0.08)
    price("more_area", a=0.03, m=0.08)
    price("less", a=0.01125, m=0.06)
    price("static", risk, backup(see))
    price("reverse", risk - directional, backup(np.maximum(opposite, see)))
    price("forward", risk + exposure, ally)
    price("project", risk + exposure - see, ally)
    price("new", risk + incoming(np.maximum(ray - visible, 0)), ally)
    price("cover", risk - incoming(np.maximum(visible - ray, 0)), ally)
    price("prior_only", risk, other=0)
    price("other_only", q=0)
    price("no_risk", q=directional)
    price("no_turn", q=risk)
    price("no_ally", other=0)
    price("no_move", m=0)
    price("no_area", a=0)
    price("prior_ally", other=backup(see))
    price("reverse_ally", other=backup(opposite))
    price("self_ally", other=current)
    price("fan_ally", other=backup(incoming(fan)))
    price("shot_ally", other=backup(incoming(z["firing"][ix])))
    price("hurt_ally", other=backup(incoming(z["contact"][ix])))
    price("lag", pace=old)
    price("wrong_site", area=z["swap"][ix])
    price("wrong_actor", area=swap(access), pace=swap(move))
    price("wrong_assignment", q=swap(total), other=swap(ally))
    price("wrong_casualty", q=swap(risk) + directional)
    price("wrong_projection", q=risk + swap(directional), other=swap(ally))
    price("team_casualty", q=team(risk, live) + directional)
    price("team_projection", q=risk + team(directional, live), other=team(ally, live))
    price("team", q=team(total, live), other=team(ally, live))
    price("no_lead", area=area)
    price("lead", area=depth)
    price("attack", q=law["prior"].reshape(n, 10, 5).sum(2) + directional)
    price("T_only", q=total * (SIDE == 0), other=ally * (SIDE == 0))
    price("CT_only", q=total * (SIDE == 1), other=ally * (SIDE == 1))
    # B near a site can be replaced by an alternative holding the same
    # lane against the hypothetical killer A. Exclude B's own answer.
    safety = area * (1 - current)
    nearest = backup(area)
    protected = backup(safety)
    shot = np.maximum(visible, ray)

    def contest(edge):
        assist = (edge[:, REV] * safety[:, J]).reshape(n, 10, 5)
        return np.where(~np.eye(5, dtype=bool), assist[:, :, None, :], 0).max(3).reshape(n, 50)

    def recover(v):
        # For a victim B, sum attack edges A->B weighted by the held
        # probability of this first kill. The coverage already excludes B.
        return victim(law["prior"] * v)

    defended = recover(contest(shot))
    price("replace", q=total - defended)
    price("replace_back", q=total - recover(contest(np.maximum(visible, back))))
    price("replace_ready", q=total - recover(contest(z["ready"][ix])))
    price("replace_fan", q=total - recover(contest(np.maximum(shot, fan))))
    price("replace_wrong", q=total - swap(defended))
    price("replace_safe", q=total - risk * protected)
    price("replace_near", q=total - risk * nearest)
    price("replace_missing", q=total + risk * nearest - defended)
    for key, v in law.items():
        if key != "prior":
            price("victim_" + key, q=victim(v) + directional)
    np.savez(
        OUT / f"birchflow-{s}-factors-local.npz",
        r=r,
        focus=focus,
        disabled=disabled,
        access=access,
        move=move,
        risk=risk,
        opposite=opposite,
        exposure=exposure,
        see=see,
        ally=ally,
        raw=raw,
        defended=defended,
    )
    flags = dict(
        projected=(exposure > 0.1).any(1),
        entry=((exposure > 0.1) & (see <= 0.1)).any(1),
        escape=((exposure <= 0.1) & (see > 0.1)).any(1),
        quiet=(current <= 0.1).all(1),
        answer=(defended > 0.01).any(1),
        bunched=(nearest > 0.6).any(1),
    )
    return out, flags


def value(frame, rows, z, s, ix, bank):
    r = z["r"][ix]
    h = frame.iloc[r].reset_index(drop=True)
    y = h.win.to_numpy()
    adjustments, flags = tactical(z, s, ix, bank)
    flags.update(start=h.seconds.to_numpy() == 10, later=h.seconds.to_numpy() > 10)
    for policy in ("clock", "review"):
        (start,) = load(f"zephyrblend-{s}-{policy}", r, "double")
        (prior,) = load(f"zephyrflow-{s}-{policy}", r, "yarn")
        outcomes = prior @ LINK
        p = {k: (start + delta).clip(outcomes[:, 3], 1 - outcomes[:, 2]) for k, delta in adjustments.items()}
        p["double"] = start
        np.savez(OUT / f"birchflow-{s}-{policy}-local.npz", r=r, **p)
        scores = {k: dict(win=(v - y) ** 2) for k, v in p.items()}
        tests = [("double", k) for k in adjustments]
        tests.extend((k, "bold") for k in adjustments if k != "bold")
        begin = len(rows)
        compare(rows, s, policy, "all", h, scores, tests, r >= 0)
        w = weights(h) if policy == "review" else np.full(len(r), 1 / len(r))
        stats = {k: calibrate(y, v, w) for k, v in p.items()}
        for line in rows[begin:]:
            line.update({"ref_" + key: v for key, v in stats[line["ref"]].items()})
            line.update(stats[line["model"]])
        for name, sel in flags.items():
            compare(rows, s, policy, name, h, scores, [("double", "bold"), ("reverse", "bold"), ("team", "bold")], sel)


def assess(frame, rows, z, s, ix, bank):
    sub = frame.iloc[z["r"][ix]].reset_index(drop=True)
    pos = z["pos"][ix]
    target = np.eye(51)[pos]
    row = np.arange(len(pos))
    valid = z["valid"][ix]
    price = z["access"][ix][:, J] * SIGN[J]
    truth = target[:, :50]
    lost = (truth * price).sum(1)

    def victim(edge):
        return edge[:, REV].reshape(len(row), 10, 5).sum(2)

    stats = {}
    for key, p in bank.items():
        q = np.c_[p, 1 - p.sum(1)]
        assert q.min() > -1.0e-6 and not (p[~valid] > 1.0e-8).any()
        no = (target[:, -1] - q[:, -1]) ** 2
        hard = q[row, pos].clip(1.0e-10, 1)
        removed = (p * price).sum(1)
        stats[key] = dict(
            pair=((q - target) ** 2).sum(1),
            victim=((victim(p) - victim(truth)) ** 2).sum(1) + no,
            loss=(lost - removed) ** 2,
            log=-np.log(hard),
        )
    tests = [
        ("static", "project"),
        ("back", "project"),
        ("project", "cover"),
        ("prior", "project"),
        ("prior", "umber"),
        ("prior", "tilt_project"),
        ("tilt_back", "tilt_project"),
        ("prior", "tilt_cover"),
    ]
    compare(rows, s, "clock", "first", sub, stats, tests, pos >= 0)
    compare(rows, s, "clock", "unique", sub, stats, tests, pos < 50)


def main():
    z = read()
    d = development()[0]
    rows = []
    for s in SPLITS:
        ix = np.flatnonzero(z["folds"][s][1].any(0))
        pred = allocate(z, s, ix)
        assess(d, rows, z, s, ix, pred)
        value(d, rows, z, s, ix, pred)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "birchflow.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='double' and model=='bold'").iloc[:, :16].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
