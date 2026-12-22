"""Phosgenite. Who is shot next once everyone is out of sight?

Aragonite development readings two seconds after an injury, both
teams active preplant. Require no smoke-adjusted line between ANY
living opponents now or at the sampled pose 250 ms earlier. Contact
between samples is possible and gunfire can still be audible.
Spectator only. No evidence of intent, perception or causation.

Primary strict test on eleven-way summed Brier for unique recipient of
first positive opposing firearm HP damage in the next two seconds.
No such hit or several recipients tied on that tick share the residual
class. Keep rounds ending early. First per round selects before outcome.
Forecast a competing softmax across live slots and residual, with a
single weight vector shared by all receivers. Compare adding projected
lines to the same geometry, movement, shot and sound inputs. Refit each
variant. Strict excludes both teams, event and map. Series intervals
resample the fixed forecasts. Secondary analyses exploratory.

Raw uses resources, actions, sound and rival geometry including
projected alignment without walls. Full adds Fan and Front. Front
projects both players 500 ms, Short uses 250 ms. The Front-only fit
omits Fan. Each motion or listener control changes the first-recipient
model alone, keeping subsequent conversion probabilities fixed.
Projection uses current and preceding quarter-second positions to move
each live player horizontally for a quarter or half second with capped
speed and fixed posture and reticle. Reject moves through static walls
at eye or chest level. Ignore friction, ground support and bullet
penetration. Current smoke is held fixed. Reverse negates motion,
shift borrows the next living teammate's velocity, lag uses an older
quarter. Fan tries the receiver and rival stepping independently to
either side, ignoring velocity. These are geometric probes only.

Step and gun bins follow Aragonite's distance and friendly masking
rules. Mute drops the listener summaries while retaining own actions.
Wrong moves summaries among living teammates, old uses the previous
half second. Step and Shot only include that channel's report features.
No attacker's actual future position is used.

For nonfatal and death, factor the recipient law through immediate
survival, then first gun death of that same recipient by the original
two-second limit. Add a separately fitted softmax for first death of
someone other than the unique first recipient, including no unique
recipient. If total exceeds one, divide by the sum. Direct forecasts
the corresponding outcome without branching. Previous is Aragonite's
held direct victim law. Blend averages Full and Previous equally.
For win, fit the same price covariates given either the first damage
side and fatality flag, or the first death side and trade flag for
Previous. Now prices from the same features without conditional events.
Quiet excludes any recorded gun discharge in the last half second.
Alerts keep first qualifying clock per round. Lead measures time to
the hit and personal to the first gun shot, opposing gun damage given
or received by the named person on successful alerts.

"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from aragonitebank16 import window
from aragonitefeatures16 import sound
from aragonitescore16 import GPU, OUT, assess, complete, design, development, gather, groups, load, price
from competition16 import degrees
from gapfresh16 import rotate
from rhodonitecue16 import TriangleMesh, clear, clouds, expit, eye, logistic, obscured, rtcore_scene

SLOT = np.arange(10)
ENEMY = SLOT[:, None] // 5 != SLOT // 5
FILE = OUT / "phosgenitecue.csv"


def target(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    ix, ev = window(events, z["r"], z["tick"], 128)
    _, tick, src, dst, gun, kind, amount = ev.T
    dt = tick - z["tick"][ix]
    n = len(z["r"])

    def first(mask, who):
        lag = np.full((n, 10), 9999)
        np.minimum.at(lag, (ix[mask], who[mask]), dt[mask])
        return lag

    hostile = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    hurt = hostile & (kind == 0) & (amount > 0)
    hit = first(hurt, dst)
    dies = first((kind == 1) & (dst >= 0), dst)
    shot = first((src >= 0) & (kind == 2) & (gun == 1), src)
    personal = np.minimum(np.minimum(shot, first(hurt, src)), hit)
    earliest = hit.min(1)
    tie = hit == earliest[:, None]
    y = tie & (tie.sum(1) == 1)[:, None]
    assert (z["live"][y] & (hit[y] <= dies[y]) & (hit[y] <= 128)).all()
    death = z["dst"][:, None] == SLOT
    same = y & death
    assert (z["lag"][:, None] >= hit)[same].all()
    return dict(
        hit=y,
        nonfatal=y & (hit < dies),
        fatal=y & (hit == dies),
        same=same,
        death=death,
        later=same & (hit < dies),
        other=death & ~y,
        lead=earliest,
        personal=personal,
        tie=(tie.sum(1) > 1) & (earliest <= 128),
    )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def project(z, frame):
    bank = clouds(frame)
    x, old, prior = z["x"][:, :3].transpose(1, 0, 2, 3)
    live = z["live"]
    mask = ENEMY & live[:, :, None] & live[:, None]
    peer = rotate(live)
    row = np.arange(len(x))[:, None]
    head = eye(x)
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]

    # Latest horizontal movement, clipped to 250 units per second.
    def speed(delta):
        c = delta[:, :, :3].copy()
        c[:, :, 2] = 0
        c *= 62.5 / norm(c).clip(62.5)[:, :, None]
        return c

    vel = speed(x - old)
    shifted = vel[row, peer]
    stale = speed(old - prior)
    out = {key: np.zeros((len(x), 10, 6), "f") for key in ["short", "front", "reverse", "shift", "lag"]}
    fan = np.zeros((len(x), 10, 10), bool)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        p, a, b = np.where(mask[idx])
        r = idx[p]
        view = np.zeros_like(mask[idx])

        # Avoid sending a zero length ray to Embree.
        def push(h, c, d, scene=scene):
            ok = norm(d) > 1
            k = np.flatnonzero(ok)
            ok[k] = clear(scene, h[k], h[k] + d[k]) & clear(scene, c[k], c[k] + d[k])
            return d * ok[:, None]

        def check(h, q, w, scene=scene, r=r):
            return (clear(scene, h, q) | clear(scene, h, w)) & ~obscured(bank, r, h, q)

        for key, v, m in [
            ("short", vel, 1),
            ("front", vel, 2),
            ("reverse", vel, -2),
            ("shift", shifted, 2),
            ("lag", stale, 2),
        ]:
            li, u = np.where(live[idx])
            j = idx[li]
            d = push(head[j, u], chest[j, u], m * v[j, u])
            delta = np.zeros_like(head[idx])
            delta[li, u] = d
            extra = delta[p, b]
            view[p, a, b] = check(head[r, a] + delta[p, a], chest[r, b] + extra, head[r, b] + extra)
            altered = x[idx].copy()
            altered[:, :, :3] += delta
            align = np.exp(-degrees(altered) / 12)
            risk = align * view
            pressure = risk * ready[idx, :, None]
            out[key][idx] = np.stack(
                [
                    view.any(1),
                    view.sum(1),
                    risk.max(1),
                    pressure.max(1),
                    risk.max(2),
                    (pressure * (1 - risk.transpose(0, 2, 1))).max(1),
                ],
                -1,
            )
        span = chest[r, b] - chest[r, a]
        side = np.c_[span[:, 1], -span[:, 0], np.zeros(len(r), "f")]
        side *= 96 / norm(side).clip(1)[:, None]
        for change in [side, -side]:
            m = push(head[r, b], chest[r, b], change)
            fan[r, a, b] |= check(head[r, a], chest[r, b] + m, head[r, b] + m)
            m = push(head[r, a], chest[r, a], change)
            fan[r, a, b] |= check(head[r, a] + m, chest[r, b], head[r, b])
        del mesh, scene, tri
    align = np.exp(-degrees(x) / 12)
    open_ = fan * align
    out["fan"] = np.stack([fan.any(1), fan.sum(1), open_.max(1), open_.max(2)], -1)
    return out


def clock():
    base = load()
    h = ~base["seen"].any((1, 2, 3))
    z = {k: v[h] for k, v in base.items()}
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = z["sec"]
    return base, h, z, d, frame


def features(z, proj):
    x = z["x"]
    cur = x[:, 0]
    live = z["live"]
    row = np.arange(len(x))[:, None]
    peer = rotate(live)
    hp = cur[:, :, 5] / 100
    kit = z["kit"]
    gate = ENEMY & live[:, :, None] & live[:, None]
    ally = ~ENEMY & live[:, :, None] & live[:, None] & ~np.eye(10, dtype=bool)
    activity = z["activity"]
    p = cur[:, :, :3]
    gap = norm(p[:, :, None] - p[:, None])
    offset = cur[:, :, :3] - x[:, 1, :, :3]
    after = p + offset
    shift = norm(after[:, :, None] - after[:, None])
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (cur[:, :, 14] <= 0)
    align = np.exp(-degrees(cur) / 12)
    prev = np.exp(-degrees(x[:, 1]) / 12)
    side = live.reshape(-1, 2, 5).sum(2)
    nearby = np.exp(-gap / 600)
    threat = align * gate
    toward = threat * ready[:, :, None]
    broad = np.exp(-degrees(cur) / 45) * gate
    projected = cur.copy()
    projected[:, :, :3] += offset
    moving = np.exp(-degrees(projected) / 12) * gate
    closer = ((gap - shift) / 80).clip(-1, 1)
    loss = (((1 - hp) * live).reshape(-1, 2, 5)).sum(2)
    recent = np.exp(-activity[:, :, 0] / 15)
    base = np.stack(
        [
            np.broadcast_to(SLOT < 5, hp.shape),
            side[:, SLOT // 5] / 4,
            side[:, 1 - SLOT // 5] / 4,
            loss[:, SLOT // 5] / 4,
            hp,
            cur[:, :, 6] / 100,
            cur[:, :, 7] / 5000,
            ready,
            cur[:, :, 10],
            cur[:, :, 11],
            cur[:, :, 14] > 0,
            kit[:, :, 12] == 3,
            kit[:, :, 12] == 4,
            kit[:, :, 12] == 2,
            np.exp(-z["dist"][:, 0].min(1) / 600),
            norm(offset[:, :, :2]) / 60,
            abs(offset[:, :, 2]) / 22,
            recent,
            np.exp(-activity[:, :, 1] / 20),
            np.exp(-activity[:, :, 2] / 24),
            np.exp(-activity[:, :, 3] / 48),
            z["emit"][:, :2, 0].any(1),
            (np.exp(-gap / 300) * gate).max(1),
            (nearby * gate).sum(1),
            (nearby * ally).max(1),
            threat.max(1),
            threat.max(2),
            (threat * nearby).sum(1),
            toward.max(1),
            broad.max(1),
            broad.max(2),
            (broad * nearby * recent[:, :, None]).max(1),
            (threat * threat.transpose(0, 2, 1)).max(1),
            (prev * gate).max(1),
            moving.max(1),
            moving.max(2),
            (closer * gate * nearby).max(1),
            (nearby * gate * norm(offset[:, :, :2])[:, :, None] / 60).max(1),
        ],
        2,
    )
    a = sound(z, x)

    def hear(ch):
        # Maximum across recorded rivals, preserving receiver slot and channel.
        parts = []
        for j in range(2):
            c = ch[:, :, j]
            report = c[..., 0]
            parts.append(
                np.stack(
                    [report.max((1, 3)), report.any(3).sum(1) / 2, c[..., 1].max((1, 3)), c[..., 2].max((1, 3))], 2
                )
            )
        return parts

    steps, shots = hear(a[:, :2])
    old = np.concatenate(hear(a[:, 2:]), 2)
    audio = np.concatenate([steps, shots], 2)
    blocks = dict(state=base, audio=audio, step=steps, shot=shots, old=old, wrong=audio[row, peer], **proj)
    return {k: v.astype("f").clip(-4, 4) for k, v in blocks.items()}


def stack(features, *names):
    x = np.concatenate([features[k] for k in names], 2)
    assert np.isfinite(x).all()
    out = np.ones((*x.shape[:2], x.shape[2] + 1), "f")
    out[:, :, 1:] = x
    return out


def fit(x, live, y, cv, penalty=9):
    # Direct softmax over live recipients plus residual. Shared intercept
    # unpenalized. Seven damped Newton steps on each training fold.
    q = np.zeros_like(live, dtype=float)
    width = x.shape[-1]
    reg = np.eye(width, dtype="f") * penalty
    reg[0, 0] = 0
    assert not (y & ~live).any()

    def prob(u, beta, on):
        n = len(on)
        raw = (u @ beta).reshape(n, 10)
        mass = np.exp(raw.clip(-25, 15)) * on
        return mass / (1 + mass.sum(1, keepdims=True))

    for a, b in zip(*cv, strict=True):
        xa = x[a]
        u = xa.reshape(-1, width)
        mask = live[a]
        beta = np.zeros(width, "f")
        base = y[a].sum()
        beta[0] = np.log(base / (len(xa) - base) / (mask.sum() / len(xa)))
        want = u.T @ y[a].reshape(-1).astype("f")
        for _ in range(7):
            p = prob(u, beta, mask)
            mean = np.einsum("ij,ijk->ik", p, xa)
            grad = mean.sum(0) - want + reg @ beta
            h = u.T @ (p.reshape(-1, 1) * u) - mean.T @ mean + reg
            step = np.linalg.solve(h, grad)
            beta -= step / max(1, abs(step).max() / 1.2)
            if abs(step).max() < 0.001:
                break
        q[b] = prob(x[b].reshape(-1, width), beta, live[b])
    assert np.isfinite(q).all() and q.sum(1).max() <= 1.00001
    return q


def conditional(x, y, event, cv):
    # Train only among event cases. Predict on ALL slots in the held fold.
    p = np.zeros(event.shape)
    for a, b in zip(*cv, strict=True):
        select = a[:, None] & event
        beta = logistic(x[select].astype(float), y[select], penalty=9)
        p[b] = expit(x[b] @ beta)
    return p


def estimates(z, label, f, cv, split, prior):
    plans = dict(raw=["audio"], fan=["audio", "fan"], full=["audio", "fan", "front"], mute=["fan", "front"])
    if split == "strict":
        plans.update(front=["audio", "front"])
        plans.update({k: ["audio", "fan", k] for k in ("short", "reverse", "shift", "lag")})
        plans.update({k: [k, "fan", "front"] for k in ("step", "shot", "old", "wrong")})
    stamp = time.monotonic()
    h = {}
    for k, cols in plans.items():
        x = stack(f, "state", *cols)
        h[k] = fit(x, z["live"], label["hit"], cv)
        print(
            split,
            k,
            round(time.monotonic() - stamp, 1),
            round(((complete(h[k]) - complete(label["hit"])) ** 2).sum(1).mean(), 6),
            flush=True,
        )
    x = stack(f, "state", *plans["full"])
    # First damage either kills immediately or leaves the receiver alive.
    # In the latter case, predict whether they are first to fall.
    non = conditional(x, label["nonfatal"], label["hit"], cv)
    fall = conditional(x, label["later"], label["nonfatal"], cv)
    np.testing.assert_array_equal(label["same"], label["fatal"] | label["later"])
    wound = {k: v * non for k, v in h.items()}
    wound["direct"] = fit(x, z["live"], label["nonfatal"], cv)
    rest = fit(x, z["live"], label["other"], cv)
    death = {}
    for k, v in h.items():
        total = rest + v * ((1 - non) + non * fall)
        death[k] = total / total.sum(1, keepdims=True).clip(1)
    death["direct"] = fit(x, z["live"], label["death"], cv)
    death["previous"] = prior.sum(2)
    death["blend"] = (death["previous"] + death["full"]) * 0.5
    # Keep identical covariates for current win price and both conditional fits.
    # First branch is a nonfatal hit, second an instant fatality for that side.
    h_case = np.stack([label["nonfatal"], label["fatal"]], -1)
    k_case = label["death"][:, :, None] & (z["trade"][:, None, None] == np.arange(2))
    obs = design(z)

    def sides(a):
        return complete(a.reshape(-1, 2, 5, 2).sum(2))

    q = {k: np.stack([wound[k], h[k] - wound[k]], -1) for k in ["raw", "fan", "full"]}
    win = price(z, cv, q, obs, sides(h_case))
    win["previous"] = price(z, cv, {"previous": prior}, obs, sides(k_case))["previous"]
    win["blend"] = (win["full"] + win["previous"]) * 0.5
    return h, wound, death, win


def alerts(rows, z, frame, label, split, kind, q):
    best = q.argmax(1)
    p = q.max(1)
    r = z["r"]
    right = label[kind][np.arange(len(q)), best]
    for cut in (0.15, 0.25, 0.4):
        eligible = np.flatnonzero(p >= cut)
        if not len(eligible):
            continue
        ix = eligible[np.unique(r[eligible], return_index=True)[1]]
        hit = ix[right[ix]]
        if not len(hit):
            continue
        lead = label["lead"][hit] / 64
        personal = label["personal"][hit, best[hit]] / 64
        rows.append(
            dict(
                split=split,
                scope="alerts",
                task=kind,
                model="full",
                cut=cut,
                n=len(ix),
                hits=len(hit),
                misses=len(ix) - len(hit),
                rounds=len(np.unique(r)),
                observed=right[ix].mean(),
                forecast=p[ix].mean(),
                median_lead=np.median(lead),
                one=(lead >= 1).sum(),
                median_personal=np.median(personal),
                one_personal=(personal >= 1).sum(),
                later=label["later"][hit, best[hit]].sum(),
            )
        )
        if split == "strict" and cut == 0.25:
            for i in [hit[personal.argmax()], ix[~right[ix]][np.argmax(p[ix[~right[ix]]])]]:
                row = frame.iloc[i]
                print(
                    kind,
                    row["pair"],
                    row["map"],
                    row["round"],
                    z["tick"][i],
                    "slot0",
                    best[i],
                    round(p[i], 4),
                    right[i],
                    "damage+ticks",
                    label["lead"][i],
                    "action",
                    label["personal"][i, best[i]],
                    "later",
                    label["later"][i, best[i]],
                    "T win",
                    z["win"][i],
                    flush=True,
                )


def main():
    base, h, z, d, frame = clock()
    labels = target(z)
    print(
        "clocks", len(frame), "rounds", len(np.unique(z["r"])), {k: int(v.sum()) for k, v in labels.items()}, flush=True
    )
    proj = project(z, frame)
    f = features(z, proj)
    rows = []
    for split, cv in groups(d, dict(r=z["r"], frame=frame)):
        prior = gather(GPU, base, split)["direct"][h]
        hit, wound, death, win = estimates(z, labels, f, cv, split, prior)
        for task, models in [("hit", hit), ("nonfatal", wound), ("death", death)]:
            comparators = ["full", "blend"] if task == "death" else ["full"]
            assess(
                rows,
                z,
                frame,
                split,
                task,
                complete(labels[task]),
                {k: complete(v) for k, v in models.items()},
                comparators,
            )
            if task != "death":
                alerts(rows, z, frame, labels, split, task, models["full"])
        assess(rows, z, frame, split, "win", z["win"], win, ["full", "blend"])
        quiet = ~(z["activity"][:, :, 0] < 32).any(1)
        assess(
            rows,
            dict(r=z["r"][quiet]),
            frame.iloc[quiet],
            split,
            "quiet_hit",
            complete(labels["hit"][quiet]),
            {k: complete(v[quiet]) for k, v in hit.items()},
            ["full"],
        )
    df = pd.DataFrame(rows)
    df.to_csv(FILE, index=False, float_format="%.9f")
    print(
        df.query("split=='strict' and scope=='all' and ref in ['raw','direct','previous','fan','mute']")[
            ["task", "model", "ref", "score", "base", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
