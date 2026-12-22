"""Smithsonite. How far is either player from opening a line?

At Aragonite's +2 s preplant reading, no clear opposing eye-to-head
or eye-to-chest line now or 250 ms earlier under the smoke proxy.
All live players. Same 10,171 development clocks as Phosgenite Cue.
The 11-class primary score is summed Brier of who first takes opposing
gun HP in the next 2 s. Nobody or tied recipients use the extra class.
Compare adding the margin and closure blocks to Phosgenite Full on
strict folds. Refit teams and maps and score first clocks per round.
Strict excludes both teams, event and map. All intervals resample
series at fixed forecasts. Overlapping rows and secondary contrasts
are exploratory. Spectator geometry only. Neither hearing, sight,
tactical intent nor causal effects can be established.

Phosgenite probes both opponents moving together for 500 ms and
checks either stepping sideways by 96 units. Here move one player
at a time perpendicular to each rival line by 12, 32, 64, 128 and
192 units in both directions. Reject blocked head or chest paths.
Check incoming and outgoing rays separately and remember the first
opening on each side. Margin measures proximity, alignment, gun
readiness, one-way openings and multiple threats. Closure checks the
moving player's recent velocity along each tested axis. This samples
possible exposure near corners without simulating foot support,
acceleration, penetration, grenade travel or a true player hull.
Static holds all earlier model inputs fixed and drops closure. Near
keeps margin and closure only through 32 units. Reverse negates the
velocity in closure. Swap uses another living teammate's movement
where possible. Lag rewinds the movement by 250 ms. These controls
leave the base projections unchanged. Quiet excludes recorded gunfire
from any player in the preceding 500 ms.

Secondary score for first opposing gun death by the same deadline.
Compare direct prediction with the Phosgenite injury sequence and an
equal mix with Aragonite Direct. Reuse Phosgenite Value's named
prices fit on all training clocks. Keep killer and trade conditional
on victim fixed. Replace only the probability of each victim and
no kill, compare against the prior named win law. First calls retain
the first qualifying reading per round before checking outcomes.
Median lead and personal-action delay on hits are in seconds.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from phosgenitecue16 import (
    ENEMY,
    GPU,
    OUT,
    TriangleMesh,
    assess,
    clear,
    clock,
    clouds,
    complete,
    conditional,
    degrees,
    expit,
    eye,
    features,
    fit,
    gather,
    groups,
    logistic,
    norm,
    obscured,
    project,
    rotate,
    rtcore_scene,
    stack,
    target,
)
from phosgenitevalue16 import B, cues, economy, force, intervention, match, standard

FILE = OUT / "smithsonitecue.csv"


def survey(z, frame):
    x = z["x"][:, 0]
    live = z["live"]
    mask = ENEMY & live[:, :, None] & live[:, None]
    bank = clouds(frame)
    head = eye(x)
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    # Row, fixed player, moving rival, side, line direction.
    distance = np.full((*mask.shape, 2, 2), 999, "f")
    span = chest[:, None] - chest[:, :, None]
    tangent = np.stack([-span[..., 1], span[..., 0], np.zeros_like(span[..., 2])], 3)
    tangent /= norm(tangent).clip(1)[..., None]
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        p, a, b = np.where(mask[idx])
        r = idx[p]

        def travel(origin, direction, scene=scene):
            return scene.run(
                np.ascontiguousarray(origin, dtype="f"), np.ascontiguousarray(direction, dtype="f"), query="DISTANCE"
            )

        for k, sign in enumerate((-1, 1)):
            v = sign * tangent[r, a, b]
            length = np.minimum(travel(head[r, b], v), travel(chest[r, b], v))
            length[norm(v) < 0.99] = 0
            result = np.full((len(r), 2), 999, "f")
            for u in (12, 32, 64, 128, 192):
                ix = np.flatnonzero((length > u) & (result.max(1) > u))
                if not len(ix):
                    continue
                row = r[ix]
                fixed = a[ix]
                mover = b[ix]
                delta = v[ix] * u
                h = head[row, fixed]
                q = head[row, mover] + delta
                ch = chest[row, fixed]
                cq = chest[row, mover] + delta
                mutual = clear(scene, h, q)
                incoming = mutual | clear(scene, h, cq)
                outgoing = mutual | clear(scene, q, ch)
                for j, (test, start, end) in enumerate(((incoming, h, cq), (outgoing, q, ch))):
                    use = np.flatnonzero(test & (result[ix, j] > u))
                    if len(use):
                        good = ~obscured(bank, row[use], start[use], end[use])
                        result[ix[use[good]], j] = u
            distance[r, a, b, k] = result
        del mesh, scene, tri
    assert (distance[~mask] == 999).all()
    return distance, tangent


def directional(z, dist, tangent):
    x, prev, old = z["x"][:, :3].transpose(1, 0, 2, 3)
    live = z["live"]
    peer = rotate(live)
    row = np.arange(len(x))[:, None]
    v = x[:, :, :3] - prev[:, :, :3]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    aim = np.exp(-degrees(x) / 14)
    armed = aim * ready[:, :, None]
    quality = armed * (1 - 0.65 * armed.transpose(0, 2, 1))
    dx = dist[..., 0]
    dy = dist[..., 1]

    def pair(d1, d2):
        return d1.max(3), d2.max(3).transpose(0, 2, 1)

    def pool(a, b):
        pressure = np.maximum(a, b)
        lock = pressure * quality
        second = np.partition(lock, -2, axis=1)[:, -2]
        return np.stack(
            [
                a.max(1),
                b.max(1),
                pressure.sum(1),
                pressure.max(2),
                (a * quality).max(1),
                (b * quality).max(1),
                second,
                (pressure * armed).max(2),
            ],
            2,
        )

    def weight(r, limit):
        return np.exp(-r / 82) * (r <= limit)

    def margin(limit):
        in_, out = weight(dx, limit), weight(dy, limit)
        a, b = pair(in_, out)
        c, d = pair(in_ * (dx < dy), out * (dy < dx))
        return np.concatenate([pool(a, b), np.stack([c.max(1), d.max(1)], 2)], 2)

    def closure(delta, limit):
        approach = (delta[:, None] * tangent).sum(3)
        speed = np.stack([-approach, approach], 3).clip(0, 62.5)

        def score(r):
            return speed / 50 * np.exp(-r / (12 + 2 * speed)) * (r <= limit)

        a, b = pair(score(dx), score(dy))
        return pool(a, b)

    blocks = dict(
        margin=margin(192),
        advance=closure(v, 192),
        near=margin(32),
        step32=closure(v, 32),
        inverse=closure(-v, 192),
        other=closure(v[row, peer], 192),
        older=closure(prev[:, :, :3] - old[:, :, :3], 192),
    )
    for key, value in blocks.items():
        assert np.isfinite(value).all() and not value[~live].any(), key
    return blocks


def value(base):
    body, danger = force(base, cues(base), "full")
    x = np.column_stack(economy(base, body, danger))
    return x, intervention(base, body, danger), match(base)


def conversion(base, subset, obs, cv, prior, death):
    x, effects, ev = obs
    prob = np.empty((len(ev), 101))
    for train, test in zip(*cv, strict=True):
        normal = standard(x, train)
        beta = logistic(
            np.c_[normal[train], effects[np.flatnonzero(train), ev[train]]], base["win"][train], penalty=125
        )
        prob[test] = expit((normal[test] @ beta[:-11])[:, None] + effects[test] @ beta[-11:])
    prices = prob[subset]
    original = prior.reshape(len(prior), 100)
    payoff = np.repeat(B, 2)
    mass = np.stack([original[:, payoff == j].sum(1) for j in range(10)], 1)
    assert (mass[base["live"][subset]] > 0).all()
    ratio = original / mass[:, payoff].clip(1e-55)
    p = {"named": (prices * complete(original)).sum(1)}
    for k, val in death.items():
        if k == "previous":
            continue
        v = complete(ratio * val[:, payoff])
        np.testing.assert_allclose(v[:, -1], 1 - val.sum(1), atol=1.0e-7)
        p[k] = (prices * v).sum(1)
    return p


def forecasts(z, labels, f, cv, split, prior):
    start = time.monotonic()
    plans = dict(prior=[], static=["margin"], full=["margin", "advance"])
    if split == "strict":
        plans.update(
            near=["near", "step32"], reverse=["margin", "inverse"], swap=["margin", "other"], lag=["margin", "older"]
        )
    hit = {}
    death = {}
    for name, cols in plans.items():
        x = stack(f, "state", "audio", "fan", "front", *cols)
        hit[name] = fit(x, z["live"], labels["hit"], cv)
        print(
            split,
            name,
            round(time.monotonic() - start, 1),
            round(((complete(hit[name]) - complete(labels["hit"])) ** 2).sum(1).mean(), 8),
            flush=True,
        )
        if name in ("prior", "full"):
            non = conditional(x, labels["nonfatal"], labels["hit"], cv)
            fall = conditional(x, labels["later"], labels["nonfatal"], cv)
            other = fit(x, z["live"], labels["other"], cv)
            risk = other + hit[name] * (1 - non + non * fall)
            death[name] = risk / risk.sum(1, keepdims=True).clip(1)
            if name == "full":
                death["direct"] = fit(x, z["live"], labels["death"], cv)
    death["previous"] = np.stack([prior[:, j == B].sum((1, 2)) for j in range(10)], 1)
    for model in ["prior", "full", "direct"]:
        death["blend_" + model] = 0.5 * (death[model] + death["previous"])
    return hit, death


def calls(rows, z, frame, label, split, pred, dist):
    best = pred["full"].argmax(1)
    p = pred["full"].max(1)
    valid = label["hit"][np.arange(len(best)), best]
    old = pred["prior"][np.arange(len(best)), best]
    for cut in [0.15, 0.25, 0.4]:
        sel = np.flatnonzero(p >= cut)
        ix = sel[np.unique(z["r"][sel], return_index=True)[1]]
        hit = ix[valid[ix]]
        if not len(hit):
            continue
        lead = label["lead"][hit] / 64
        action = label["personal"][hit, best[hit]] / 64
        rows.append(
            dict(
                split=split,
                scope="calls",
                task="hit",
                model="full",
                cut=cut,
                n=len(ix),
                hits=len(hit),
                miss=len(ix) - len(hit),
                rounds=len(np.unique(z["r"])),
                observed=valid[ix].mean(),
                forecast=p[ix].mean(),
                lead=np.median(lead),
                personal=np.median(action),
                one=(lead >= 1).sum(),
                one_personal=(action >= 1).sum(),
            )
        )
        if split == "strict" and cut == 0.25:
            for value in (True, False):
                sub = ix[valid[ix] == value]
                i = sub[(p[sub] - old[sub]).argmax()]
                a = frame.iloc[i]
                b = best[i]
                print(
                    "Example",
                    value,
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][i],
                    "slot0",
                    b,
                    "prior",
                    old[i],
                    "pred",
                    p[i],
                    "revealing mover",
                    dist[i, :, b, :, 0].min(),
                    "advancing rival",
                    dist[i, b, :, :, 1].min(),
                    "lead",
                    label["lead"][i],
                    "personal",
                    label["personal"][i, b],
                    "actual",
                    np.flatnonzero(label["hit"][i]),
                    "later",
                    label["later"][i, b],
                    "T won",
                    z["win"][i],
                    flush=True,
                )


def descriptions(z, frame, y, dist, prob, rows):
    own = dist[..., 0].min((1, 3))
    other = dist[..., 1].min((2, 3))
    closest = np.minimum(own, other)
    for gap, limit in [(0, 12), (12, 32), (32, 64), (64, 128), (128, 192), (192, 999)]:
        m = (closest > gap) & (closest <= limit) & z["live"]
        rows.append(
            dict(
                split="strict",
                scope="slot",
                task="hit",
                model="full",
                cut=limit,
                n=m.sum(),
                hits=y["hit"][m].sum(),
                observed=y["hit"][m].mean(),
                forecast=prob["full"][m].mean(),
                baseline=prob["prior"][m].mean(),
            )
        )
    quiet = ~(z["activity"][:, :, 0] < 32).any(1)
    for key, m in [("quiet", quiet), ("within32", (closest <= 32).any(1))]:
        assess(
            rows,
            dict(r=z["r"][m]),
            frame.iloc[m],
            "strict",
            key,
            complete(y["hit"][m]),
            {k: complete(v[m]) for k, v in prob.items()},
            ["full"],
        )


def main():
    timer = time.monotonic()
    base, h, z, d, frame = clock()
    labels = target(z)
    dist, axis = survey(z, frame)
    f = features(z, project(z, frame))
    f.update(directional(z, dist, axis))
    print("geometry", len(z["r"]), round(time.monotonic() - timer, 1), flush=True)
    obs = value(base)
    rows = []
    for s, all_cv in groups(d, dict(r=base["r"], frame=d.iloc[base["r"]])):
        cv = tuple(v[:, h] for v in all_cv)
        prior = gather(GPU, base, s)["direct_edges"][h]
        hit, death = forecasts(z, labels, f, cv, s, prior)
        win = conversion(base, h, obs, all_cv, prior, death)
        assess(
            rows,
            z,
            frame,
            s,
            "hit",
            complete(labels["hit"]),
            {k: complete(v) for k, v in hit.items()},
            ["full", "static"],
        )
        assess(
            rows,
            z,
            frame,
            s,
            "death",
            complete(labels["death"]),
            {k: complete(v) for k, v in death.items()},
            ["full", "blend_full", "blend_direct"],
        )
        assess(rows, z, frame, s, "win", z["win"], win, ["full", "blend_full", "blend_direct"])
        calls(rows, z, frame, labels, s, hit, dist)
        if s == "strict":
            descriptions(z, frame, labels, dist, hit, rows)
            with np.load(OUT / "phosgenitebridge-review-local.npz") as saved:
                np.testing.assert_allclose(win["named"], saved["named"][h], atol=1e-7)
        print("done", s, round(time.monotonic() - timer, 1), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
