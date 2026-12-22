"""Hausmannite. Does potential contact favor the team holding a lane?

Exploratory development study. All Aragonite preplant readings two
seconds after a wound. Goethite Pair is the round reference. Use the
same held development refits. Strict excludes teams, event and map.
Teams permits map and Maps excludes map alone. First takes the first
eligible pause in each round per subset. Equal averages within rounds
before scoring across rounds. Series intervals resample fixed forecasts.
Numerous development screens of residuals informed the signals and
weights. The intervals omit selection and refit uncertainty.

For each rival pair within 1,800 units cast rays to plausible positions
of player j from i's current eyes. Probe eight horizontal steps at
64, 160 and 320 units from j, rejecting moves blocked at current chest
or eye height. This is a geometry proxy. The probes can miss vertical
motion, posture, collisions or a changing smoke. Average using exp(1.5
times alignment with j's last 250 ms motion), with the inner product
shrunk for displacements under 55 units. Speed is the displacement
divided by 55, capped at one. Coverage C(i,j) is the fraction seen
by unflashed i through geometry and the current smoke proxy, checking
both head and torso. These spectator inputs do not establish actual
perception, communication, intent or the causal effect of a play.

Assign three values to each live j using only prefix information.
Anchor rewards low speed at likely contested sites, multiplying
1 minus speed by j's site proximity and the highest C(i,j) times i's
proximity. Proximity is exp(-distance/1100) times the absolute site
weight difference, using the same bomb and attacker distances as
Braunite. Caught penalizes moving above .3 speed with j's proximity
times the highest coverage weighted toward unreturned angles. Those
angles use i's facing score times one minus j's return score with
fixed yaw at each probe. Facing awards .3, .3 and .4 for crossing
cosine .64, .92 and .989, cumulatively. Active credits j's recent gun
damage dealt under unequal numbers, using exp(-ticks/36) times the
largest incoming coverage. No hit in two seconds uses 200 ticks.
Guard changes Pair log odds by the T minus CT sum of 1.2 times Anchor,
-.7 times the Caught amount and .6 times Active. Core drops Active.
Hold drops Caught. No_pair uses Full as the reference instead.

Reverse reverses motion. Static removes directional weighting while
retaining speed. Wrong rotates speed and direction among live allies.
Borrow rotates only direction. Prior uses the preceding 250 ms. Swap
cycles complete coverage scores by shooter and target. Smokeless drops
smoke. Distance substitutes exp(-current range/600). Wrong_site
exchanges site weights. First shifts count one per round at each
threshold, oriented toward the team whose probability increased.

Lane adjusts Tantalite's marginal two-second first gun damage and
first gun kill with trade laws separately. Multiply event probabilities
by exp(.75 times the larger of the two directional coverages), giving
a .3 factor to unready observers. Renormalize with the unchanged
no-event mass. Damage scores the ordered shooter and recipient plus
the residual including no unique recipient. Kill adds whether the
first killer is traded within 96 ticks. Trade is the unconditional
probability. Blocked means no opposing ray now or 250 ms ago. Odds_only
retains the original identity mix with Lane's event mass. Choice_only
retains the original event mass with Lane's identity mix. Conditional
scores diagnose identity among realized events. Stage_lane integrates
the revised kill law using fixed Tantalite prices and transfers the
logit difference to Pair. Joint combines this with Guard.

Use BRAUNITE_CACHE pointing to the directory of Goethite price outputs.
No actual future encounter, first hit or trade enters any prediction.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from goethiteprice16 import FILE as PRIOR
from goethiteprice16 import OUT, assess, development, equal, gather, odds, perturb, reserves, sample
from goethitevalue16 import TriangleMesh, clear, clouds, direction, norm, obscured, rotate, rtcore_scene, unit
from phosgenitevalue16 import SIGN, gap, side
from tantalitescore16 import MODEL, PRICE, A, B, complete

FILE = OUT / "hausmannitevalue.csv"


def bank(z, frame):
    live = z["live"]
    x = z["x"][:, 0]
    pos = x[:, :, :3]
    eye = pos.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest = pos.copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    smoke = clouds(frame.assign(seconds=z["sec"]))
    theta = np.arange(8) * np.pi / 4
    ray = np.stack([np.cos(theta), np.sin(theta), np.zeros(8)], 1)
    steps = np.concatenate([scale * ray for scale in (64, 160, 320)]).astype("f")
    valid = np.zeros((*live.shape, len(steps)), bool)
    d = norm(pos[:, :, None] - pos[:, None])
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(live[:, :, None] & live[:, None] & rival & (d <= 1800))
    clear_ray = np.zeros((len(r), len(steps)), bool)
    open_ray = np.zeros_like(clear_ray)
    for name, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, b = np.where(live[idx])
        u = idx[a]
        v = np.arange(len(u) * len(steps))
        q = v // len(steps)
        k = v % len(steps)
        base = eye[u[q], b[q]]
        torso = chest[u[q], b[q]]
        valid[u[q], b[q], k] = clear(scene, base, base + steps[k]) & clear(scene, torso, torso + steps[k])
        lanes = np.flatnonzero(np.isin(r, idx))
        for lo in range(0, len(lanes), 12000):
            ix = lanes[lo : lo + 12000]
            a, b = np.where(valid[r[ix], j[ix]])
            src = eye[r[ix[a]], i[ix[a]]]
            dst = chest[r[ix[a]], j[ix[a]]] + steps[b]
            top = eye[r[ix[a]], j[ix[a]]] + steps[b]
            line = clear(scene, src, dst) | clear(scene, src, top)
            clear_ray[ix[a], b] = line
            ok = np.flatnonzero(line)
            line[ok] &= ~obscured(smoke, r[ix[a[ok]]], src[ok], dst[ok])
            open_ray[ix[a], b] = line
        del mesh, scene, tri
    return (r, i, j), valid, steps, open_ray, clear_ray


def lanes(z, bank):
    h, valid, steps, current, raw = bank
    r, i, j = h
    x = z["x"][:, 0]
    delta = x[:, :, :2] - z["x"][:, 1, :, :2]
    stale = z["x"][:, 1, :, :2] - z["x"][:, 2, :, :2]
    pace = delta / norm(delta)[..., None].clip(55)
    older = stale / norm(stale)[..., None].clip(55)
    peer = rotate(z["live"])
    yaw = direction(x)
    proj = unit(steps[:, :2])
    step = pace @ proj.T
    before = older @ proj.T
    vec = unit(x[r, j, None, :2] + steps[:, :2] - x[r, i, None, :2])
    face = (vec * yaw[r, i, None]).sum(2)
    turn = -(vec * yaw[r, j, None]).sum(2)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0) & (z["kit"][:, :, 12] >= 4)
    gun = 0.3 + 0.7 * ready
    speed = norm(pace)
    obs = valid[r, j]
    view = current & (x[r, i, 14, None] <= 0)
    opened = raw & (x[r, i, 14, None] <= 0)
    peer_j = peer[r, j]
    result = {}
    for tag, line, advance, angle, back, move in [
        ("real", view, step[r, j], face, turn, speed[r, j]),
        ("reverse", view, -step[r, j], face, turn, speed[r, j]),
        ("static", view, 0, face, turn, speed[r, j]),
        ("wrong", view, step[r, peer_j], face, turn, speed[r, peer_j]),
        ("borrow", view, step[r, peer_j], face, turn, speed[r, j]),
        ("prior", view, before[r, j], face, turn, norm(older[r, j])),
        ("smokeless", opened, step[r, j], face, turn, speed[r, j]),
        ("distance", np.exp(-norm(x[r, i, :3] - x[r, j, :3]) / 600)[:, None], step[r, j], face, turn, speed[r, j]),
        (
            "wrong_aim",
            view,
            step[r, j],
            (vec * yaw[r, peer[r, i], None]).sum(2),
            -(vec * yaw[r, peer_j, None]).sum(2),
            speed[r, j],
        ),
    ]:
        w = np.exp(1.5 * advance) * obs
        w /= w.sum(1, keepdims=True).clip(0.01)
        look = (angle > 0.64) * 0.3 + (angle > 0.92) * 0.3 + (angle > 0.989) * 0.4
        reply = (back > 0.64) * 0.3 + (back > 0.92) * 0.3 + (back > 0.989) * 0.4
        dist = w * line
        cover = dist.sum(1)
        trap = (dist * look * (1 - reply)).sum(1)
        blind = (dist * (1 - reply)).sum(1)
        result[tag] = (cover, trap, blind, move)
    return result, gun, speed


def signals(z, bank, details):
    h = bank[0]
    r, i, j = h
    by, _, speed = details
    _, quiet, dist, p = reserves(z)
    lag = z["activity"][:, :, 1]
    rival = z["dist"][:, 0]
    other = (1 - p[:, None]) * rival[:, 0] + p[:, None] * rival[:, 1]
    clear = abs(2 * p - 1)[:, None]
    near = np.exp(-dist / 1100) * clear
    far = np.exp(-other / 1100) * clear
    dealt = np.exp(-lag / 36)
    unequal = (gap(side(z["live"])) != 0)[:, None]

    def peak(v):
        out = np.zeros_like(speed)
        np.maximum.at(out, (r, j), v)
        return out

    def terms(values, q):
        cover, trap, blind, move = values
        anchor = peak(cover * q[r, i] * (1 - move)) * q
        caught = peak(trap * (move > 0.3)) * q
        active = peak(cover) * dealt * unequal
        return dict(
            anchor=anchor,
            caught=-caught,
            active=active,
            guard=1.2 * anchor - 0.7 * caught + 0.6 * active,
            core=1.2 * anchor - 0.7 * caught,
            hold=1.2 * anchor + 0.6 * active,
            live=peak(cover * q[r, i]) * q,
            hidden=anchor * quiet,
            near=peak(cover * (1 - move)) * q,
            angle=peak(trap * q[r, i] * (1 - move)) * q,
            early=peak(cover * q[r, i] * move) * q,
            blind=-peak(blind * move) * q,
        )

    primary = terms(by["real"], near)
    raw = primary.copy()
    cover = peak(by["real"][0])
    now = z["seen"][r, 0, i, j].astype("f")
    approach = by["real"][3]
    actual = terms((now, by["real"][1], by["real"][2], approach), near)
    raw["current"] = actual["guard"]
    raw["all_exposed"] = terms((np.ones_like(now), by["real"][1], by["real"][2], approach), near)["guard"]
    prior = rotate(z["live"])
    raw.update(
        rotated_hit=primary["core"] + 0.6 * cover * np.take_along_axis(dealt, prior, axis=1) * unequal,
        earlier_hit=primary["core"] + 0.6 * cover * np.exp(-abs(lag - 64) / 36) * unequal,
        any_hit=primary["core"] + 0.6 * cover * dealt,
        health=primary["core"] + 0.6 * cover * np.exp(-z["activity"][:, :, 2] / 36) * unequal,
        slow=primary["guard"] * 0.5,
        fast=primary["guard"] * 1.5,
        carrier=primary["guard"] * z["kit"][:, :, 0].any(1)[:, None],
    )
    for name, values in by.items():
        if name == "real":
            continue
        alt = terms(values, near)
        raw[name] = alt["guard"]

    for name, q in [
        ("wrong_site", far),
        ("both", near + far),
        ("flat", np.ones_like(near)),
        ("soft", np.exp(-dist / 1100)),
    ]:
        alt = terms(by["real"], q)
        raw[name] = alt["guard"]

    raw.update(across=primary["core"] + 0.6 * cover * dealt * (~unequal))
    assert not np.any(primary["guard"][~z["live"]])
    return {k: v @ SIGN for k, v in raw.items()}, primary


def exposure(z, bank, details):
    h = bank[0]
    r, i, j = h
    by, gun, speed = details

    def edges(v):
        a = np.zeros((len(speed), 50))
        a[r, i * 5 + j % 5] = v
        return a

    rev = B * 5 + A % 5

    def mx(v):
        return np.maximum(v, v[:, rev])

    def plus(v):
        return v + v[:, rev]

    raw = {}
    for name, (cover, *_) in by.items():
        if name in ("wrong_aim", "borrow"):
            continue
        a = edges(cover * gun[r, i])
        raw[name] = 0.75 * mx(a)
    cover, trap, blind, _ = by["real"]
    raw.update(
        see=0.75 * mx(edges(cover)),
        trap=1.5 * plus(edges(trap)),
        blind=1.1 * plus(edges(blind)),
        one=edges(cover),
        sum=0.6 * plus(edges(cover * gun[r, i])),
        hide=raw["real"] * (~z["seen"].any((1, 2, 3)))[:, None],
    )
    peer = rotate(z["live"])
    relabel = peer[:, A] * 5 + peer[:, B] % 5
    raw["swap"] = np.take_along_axis(raw["real"], relabel, axis=1)
    raw["uniform"] = np.full_like(raw["real"], 0.16)
    raw["low"] = raw["real"] - 0.1
    raw["lane"] = raw.pop("real")
    return raw


def shift(q, d):
    a = q * np.exp(d)
    return a / (a.sum(1) + (1 - q.sum(1)).clip(min=0))[:, None]


def links(prob, offsets, k):
    m = prob.sum(1, keepdims=True)
    out = {"original": prob}
    for tag, d in offsets.items():
        out[tag] = shift(prob, np.repeat(d, k, axis=1) if k == 2 else d)
    new = out["lane"]
    mass = new.sum(1, keepdims=True)
    out.update(odds_only=prob * mass / m.clip(1e-25), choice_only=new * m / mass.clip(1e-25))
    for key, val in out.items():
        assert np.isfinite(val).all() and val.min() >= 0 and val.sum(1).max() <= 1 + 1.0e-6, key
    return out


def exchange(rows, z, frame, s, offsets, pred):
    f = gather(MODEL, z, s)["full"]
    probabilities = f[:, :, 0]
    killer = f[:, :, 3:5].reshape(len(f), 100)
    dead = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    truth = complete(dead[:, :, None] & (z["trade"][:, None, None] == np.arange(2)))
    hidden = ~z["seen"].any((1, 2, 3))
    prices = gather(PRICE, z, s)["pair"]
    ref = (complete(killer) * prices).sum(1)
    for prob, k, task, y in [(probabilities, 1, "damage", complete(z["edge"])), (killer, 2, "kill", truth)]:
        cases = links(prob, offsets, k)
        sums = {name: q.sum(1) for name, q in cases.items()}
        for name, mask in [("", np.ones(len(hidden), bool)), ("blocked_", hidden)]:
            a = dict(r=z["r"][mask])
            subset = frame.iloc[np.flatnonzero(mask)]
            scores = {key: complete(q[mask]) for key, q in cases.items()}
            assess(rows, a, subset, s, name + task, y[mask], scores, ["lane"])
            assess(
                rows,
                a,
                subset,
                s,
                name + task + "_event",
                1 - y[mask, -1],
                {key: q[mask] for key, q in sums.items()},
                ["lane"],
            )
        obs = y[:, -1] == 0
        subset = frame.iloc[np.flatnonzero(obs)]
        scores = {
            tag: q[obs] / q[obs].sum(1, keepdims=True).clip(1e-25)
            for tag, q in cases.items()
            if tag in ["lane", "original", "smokeless", "wrong", "swap", "reverse", "static", "blind"]
        }
        assess(rows, dict(r=z["r"][obs]), subset, s, task + "_conditional", y[obs, :-1], scores, ["lane"])
        if k == 2:
            for key in ("lane", "blind", "trap", "low", "choice_only", "odds_only"):
                alt = (complete(cases[key]) * prices).sum(1)
                change = odds(alt) - odds(ref)
                pred["stage_" + key] = perturb(pred["pair"], change)
                if key == "lane":
                    pred["joint"] = perturb(pred["guard"], change)
            trade = {key: q[:, 1::2].sum(1) for key, q in cases.items()}
            assess(rows, z, frame, s, "trade", z["trade"], trade, ["lane"])


def moves(rows, z, frame, pred, slots):
    p = pred["guard"]
    q = pred["pair"]
    y = z["win"]
    for cut in [0.025, 0.05, 0.075]:
        ids = np.flatnonzero(abs(p - q) >= cut)
        idx = ids[np.unique(z["r"][ids], return_index=True)[1]]
        if not len(idx):
            continue
        up = p[idx] > q[idx]
        hit = up == y[idx]
        after = np.where(up, p[idx], 1 - p[idx])
        prior = np.where(up, q[idx], 1 - q[idx])
        rows.append(
            dict(
                split="strict",
                scope="call",
                task="win",
                model="guard",
                ref="pair",
                cut=cut,
                n=len(idx),
                rounds=len(np.unique(z["r"])),
                hits=hit.sum(),
                miss=(~hit).sum(),
                forecast=after.mean(),
                observed=hit.mean(),
                prior=prior.mean(),
                score=((after - hit) ** 2).mean(),
                base=((prior - hit) ** 2).mean(),
                gain=((prior - hit) ** 2 - (after - hit) ** 2).mean(),
            )
        )
        if cut == 0.05:
            for outcome in (True, False):
                for positive in (True, False):
                    subset = idx[(hit == outcome) & (up == positive)]
                    if not len(subset):
                        continue
                    a = subset[np.argmax(abs(p[subset] - q[subset]))]
                    row = frame.iloc[a]
                    print(
                        "case",
                        row.pair,
                        row["map"],
                        row["round"],
                        z["tick"][a],
                        "prob",
                        q[a],
                        p[a],
                        "T",
                        y[a],
                        "live",
                        np.flatnonzero(z["live"][a]),
                        "anchor",
                        slots["anchor"][a].round(3),
                        "caught",
                        slots["caught"][a].round(3),
                        "active",
                        slots["active"][a].round(3),
                        "guard",
                        slots["guard"][a].round(3),
                        "kill",
                        z["src"][a],
                        z["dst"][a],
                        z["kill_lag"][a],
                        "traded",
                        z["trade"][a],
                    )


def main():
    t = time.monotonic()
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    data = bank(z, frame)
    details = lanes(z, data)
    opts, slots = signals(z, data, details)
    offsets = exposure(z, data, details)
    print("features", len(data[0][0]), round(time.monotonic() - t, 2))
    y = z["win"]
    rows = []
    for s in ("strict", "teams", "maps"):
        ref = gather(PRIOR, z, s)
        p = ref["pair"]
        pred = {key: perturb(p, v) for key, v in opts.items()}
        pred.update(pair=p, full=ref["full"], no_pair=perturb(ref["full"], opts["guard"]))
        exchange(rows, z, frame, s, offsets, pred)
        assess(rows, z, frame, s, "win", y, pred, ["guard"])
        equal(rows, z, frame, s, pred, "guard")
        parity = gap(side(z["live"])) == 0
        blocked = ~z["seen"].any((1, 2, 3))
        carried = z["kit"][:, :, 0].any(1)
        for name, mask in [
            ("both", parity & blocked),
            ("other", ~(parity & blocked)),
            ("even", parity),
            ("unequal", ~parity),
            ("carried", carried),
            ("loose", ~carried),
        ]:
            trial = {
                key: pred[key][mask]
                for key in [
                    "pair",
                    "full",
                    "guard",
                    "core",
                    "hold",
                    "wrong",
                    "borrow",
                    "wrong_site",
                    "smokeless",
                    "stage_lane",
                ]
            }
            assess(rows, dict(r=z["r"][mask]), frame.iloc[np.flatnonzero(mask)], s, name, y[mask], trial, ["guard"])
        if s == "strict":
            moves(rows, z, frame, pred, slots)
        print(s, round(time.monotonic() - t, 1), {k: round(float(((v - y) ** 2).mean()), 7) for k, v in pred.items()})
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
