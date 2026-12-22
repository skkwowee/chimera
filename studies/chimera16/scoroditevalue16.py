"""Scorodite. Does the fate of teammates beyond a wounded pair matter?

Use Rhodonite's 7,201 nonlethal gun wounds with both players still alive
at +16 ticks, round active, preplant. Predict the wounded side's win at
that tick. The primary contrast is Full vs Pair, with both fits using
the same resources, objective access, local spacing and fight pressure.
Other contrasts are exploratory. The first clock uses the first eligible
wound per round, breaking simultaneous ties by victim slot. It does not
require the earlier wounds in that round to have survived their updates.

Pair integrates over four forecast survival states of shooter and victim
through +128 ticks from the wound. Full also forecasts whether either side
loses at least one other player by then. This includes trades and losses
elsewhere on the map, through round end. It assumes independent other
losses between teams and independence from the pair given the features.
Reprice changes in team balance after subtracting up to one additional
loss per team. Training uses observed states. Held forecasts integrate
all cases including no losses, with actual outcomes only for scoring and
the hindsight diagnostic. Direct predicts round win on the same features
without casualty heads. Rhodonite's action forecasts are fixed across
price models. The exploratory compact prices retain only team assets,
site access, time, player counts and health before trial changes.
Compact uses the same action forecasts as Full. Static, Still, Wrong
and Earlier only change estimates for teammates outside the pair.
Static includes line checks and recent fire but no aim or motion.
The outside score is the mean of two binary Brier scores per wound.

All context comes from spectators. Inventory and navigation routes are
sampled at the impact tick. Health, equipment value, aim, motion, smoke
and crossfire at +16 use no later poses. Smoke and flash proxies cannot
establish awareness. Checks move combat cues among the surviving players
outside the original pair on each team, rewind heading by .25 s, remove
movement and swap collateral losses between sides. No causal claims.
An exploratory spectator alert takes the higher of the two other-loss
risks on the first qualifying clock in each round, resolving ties in
favor of the wounded side. Lead is time until the first such casualty.
Thresholds are exploratory. Refit on development data only. Strict
excludes event, teams and map.
Intervals resample series at fixed predictions. The clocks overlap.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from history16 import OUT
from irokocue16 import logistic
from refugeline16 import eye
from rhodonitecue16 import design, fit, groups, load, scaled, setup
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tidetail16 import intervals

SLOT = np.arange(10)
SAME = SLOT[:, None] // 5 == SLOT // 5
CASES = np.arange(4)
BITS = np.c_[CASES % 2, CASES // 2]


def data():
    d, z = load()
    keep = (z["pair"] > 16).all(1) & (z["remaining"] > 16) & (z["tick"] + 16 < z["plant"])
    expected = (z["now"][:, :, 5] > 0) & (z["lag"] > 16)
    keep &= ((z["x"][:, 4, :, 5] > 0) == expected).all(1)
    z = {k: v[keep] for k, v in z.items()}
    f = d.iloc[z["r"]].reset_index(drop=True)
    f["seconds"] = (z["tick"] - z["start"]) / 64
    old = design(z, f, 0)
    f["seconds"] += 0.25
    update = design(z, f, 16)
    base, forms, pricing, _ = setup(z, 16, old, update)
    assert len(f) == 7201
    z["frame"] = f
    z["cur"] = z["x"][:, 4]
    z["live"] = z["cur"][:, :, 5] > 0
    z["pair_mask"] = (z["j"][:, None] == SLOT) | (z["i"][:, None] == SLOT)
    z["other"] = z["live"] & ~z["pair_mask"]
    z["team"] = np.stack([z["own"], ~z["own"]], 1)
    z["size"] = (z["live"][:, None, :] & z["team"]).sum(2)
    z["lost"] = ((z["lag"] <= 128)[:, None, :] & z["other"][:, None, :] & z["team"]).any(2)
    assert (z["size"] > 0).all()
    assert not (z["lost"] & (z["size"] == 1)).any()
    return d, z, (base, {k: forms[k] for k in ("event", "full")}, pricing, None)


def sight(z):
    x = z["cur"]
    u = z["live"]
    active = u[:, :, None] & u[:, None, :] & ~SAME
    frame = z["frame"]
    face = eye(x)
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    bank = clouds(frame)
    view = np.zeros_like(active)
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        pos, a, b = np.where(active[idx])
        r = idx[pos]
        p = face[r, a]
        q = body[r, b]
        view[r, a, b] = (clear(scene, p, q) | clear(scene, p, face[r, b])) & ~obscured(bank, r, p, q)
        del mesh, scene, tri
    return view


def blocks(z):
    x = z["cur"]
    t = z["live"]
    k = z["kit"]
    team = z["team"] & t[:, None]
    mine = z["own"]
    sign = 2 * (z["j"] < 5) - 1
    balance = z["size"][:, 0] - z["size"][:, 1]
    left = 115 - z["frame"].seconds.to_numpy()
    urgent = np.exp(-left.clip(min=0) / 28)
    dist = z["dist"]
    access = np.exp(-dist / 1100) * t[:, None]
    held = (k[:, :, 0] > 0) & t
    carrier = (dist * held[:, None]).sum(2)
    net = access[:, 0] - access[:, 1]
    attack = net[:, :5].sum(1)
    defense = net[:, 5:].sum(1)
    focus = np.tanh(2 * attack + (carrier[:, 1] - carrier[:, 0]) / 1400)
    deny = expit((3.2 + carrier.min(1) / 220 - left) / 2) * held.any(1)
    hp = x[:, :, 5]
    gun = (k[:, :, 12] >= 4) & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)

    def edge(q):
        return (q * t * (2 * mine - 1)).sum(1)

    place = np.c_[
        sign,
        sign * urgent,
        sign * deny,
        sign * urgent * ~held.any(1),
        sign * focus * (attack - defense) * urgent,
        sign * access[:, :, :5].max((1, 2)),
        edge(k[:, :, 10]),
        balance,
        balance * 5 / z["size"].sum(1),
        z["size"] == 1,
        edge(hp / 100),
        edge(x[:, :, 6] / 100),
        edge(x[:, :, 7] / 4000),
        edge(hp < 30),
        edge(k[:, :, 1]),
        edge(k[:, :, 2]),
        edge(k[:, :, 6]),
        edge(k[:, :, 7:10].sum(2)),
        edge(gun),
    ]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=-1)
    near = np.exp(-dist / 700)
    peer = SAME & ~np.eye(10, dtype=bool)
    covered = (near * peer * t[:, None]).max(2)
    foe = (near * ~SAME * t[:, None]).max(2)
    recent = np.exp(-z["age16"] / 8)
    seen = sight(z)
    prior = z["now"]
    prev = z["x"][:, 3]
    moved = np.linalg.norm(x[:, :, :2] - prev[:, :, :2], axis=-1)
    old = degrees(prev)
    current = degrees(x)
    alt = x.copy()
    alt[:, :, 3:5] = prior[:, :, 3:5]
    earlier = degrees(alt)
    diverse = x.copy()
    rank = rotate(z["other"])
    rank = np.where(z["other"], rank, SLOT)
    row = np.arange(len(t))[:, None]
    diverse[:, :, 3:5] = x[row, rank, 3:5]
    wrong = degrees(diverse)

    def top(v):
        return (v[:, None] * team).max(2)

    # Each column in a block is relative to one side's non-duelists.
    other = z["other"]
    helpers = other[:, None, :] & team

    def maximum(v):
        return (v[:, None] * helpers).max(2)

    def total(v):
        return (v[:, None] * helpers).sum(2)

    static = np.stack(
        [
            z["size"],
            z["size"][:, ::-1],
            total(hp / 100),
            total(hp < 30),
            total(gun),
            total(x[:, :, 7] / 4000),
            maximum(foe),
            maximum(foe - covered),
            total(foe),
            total(covered),
            maximum(recent),
            total(recent),
            top(recent),
            maximum(seen.any(1)),
            total(seen.any(1)),
        ],
        axis=2,
    )
    budget = np.c_[place, z["cur"][np.arange(len(t))[:, None], np.c_[z["j"], z["i"]], 5]]

    def action(angles, index=None, motion=True):
        act = np.exp(-angles / 8) * seen
        fresh = recent if index is None else recent[row, index]
        ready = gun & (x[:, :, 14] <= 0)
        if index is not None:
            ready = ready[row, index]
        risk = act * (0.4 + 0.6 * ready[:, :, None]) * (1 + fresh[:, :, None])
        threat = risk.max(1)
        answer = risk.max(2)
        solo = (risk * other[:, :, None]).max(1)
        ratio = act * (1 - act.transpose(0, 2, 1))
        watch = (risk * z["pair_mask"][:, None, :]).max(2)
        v = [
            maximum(threat),
            total(threat),
            maximum(solo),
            maximum(ratio.max(1)),
            maximum(answer),
            maximum(threat * answer),
            maximum(threat * watch),
            maximum(threat * (hp < 35)),
            top(watch),
            top(answer),
            top(threat),
        ]
        if motion:
            # Heading and displacement change relative to the same physical rival.
            shift = (np.exp(-angles / 12) - np.exp(-old / 12)) * seen
            speed = moved if index is None else moved[row, index]
            v.extend([maximum(speed * threat), maximum(shift.max(1)), maximum(shift.max(2))])
        return np.stack(v, axis=2)

    forms = dict(
        full=action(current),
        still=action(current, motion=False),
        wrong=action(wrong, rank),
        earlier=action(earlier, motion=False),
    )
    pair = np.c_[edge((np.exp(-current / 8) * seen).max(2) * z["pair_mask"]), edge(recent * z["pair_mask"])]
    return budget, static, forms, pair


def extended(z, features, cv, law):
    budget, static, forms, pair = features
    n = len(budget)
    y = z["win"]
    lost = z["lost"]
    risk = z["size"] > 1
    opts = {k: np.concatenate([static, f], 2) for k, f in forms.items()}
    opts["static"] = static
    opts = {
        k: np.concatenate(
            [
                q,
                np.broadcast_to((z["j"] < 5)[:, None, None], (n, 2, 1)),
                np.broadcast_to(np.array([0, 1])[None, :, None], (n, 2, 1)),
            ],
            2,
        )
        for k, q in opts.items()
    }

    def shared(feature):
        diff = feature[:, 0] - feature[:, 1]
        return np.c_[budget, pair, diff]

    x = shared(opts["full"])
    q = np.arange(16)
    table = BITS[q % 4] + BITS[q // 4]
    truth = (z["pair"] <= 128) @ np.array([1, 2])
    other = lost @ np.array([1, 2])
    assert np.all(table[truth + 4 * other] <= z["size"])

    def terminal(nt, net):
        after = nt - net
        return np.c_[
            2 * (after[:, 0] - after[:, 1]),
            5 * (after[:, 0] - after[:, 1]) / after.sum(1).clip(min=1),
            3 * (after <= 0),
        ]

    # Project team counts for each state, allowing only training observations
    # to choose the corresponding pricing row. Impossible held states have zero mass.
    def rows(h, joint):
        allowed = q if joint else CASES
        numbers = z["size"][h]
        terms = terminal(np.repeat(numbers, len(allowed), axis=0), np.tile(table[allowed], (len(numbers), 1)))
        mark = 3 * np.eye(4)[allowed % 4]
        if joint:
            mark = np.c_[mark, 3 * BITS[allowed // 4]]
        return np.c_[terms, np.tile(mark, (len(numbers), 1))].reshape(len(numbers), len(allowed), -1)

    def price(x, a, b, joint):
        idx = truth + 4 * other if joint else truth
        use = table[idx[a]]
        terms = terminal(z["size"][a], use)
        h = np.c_[x[a], terms, 3 * np.eye(4)[truth[a]]]
        if joint:
            h = np.c_[h, 3 * lost[a]]
        coef = logistic(h, y[a], penalty=100)
        m = x.shape[1]
        return expit((x[b] @ coef[:m])[:, None] + rows(b, joint) @ coef[m:])

    p = {k: np.zeros((n, 2)) for k in opts}
    win = {k: np.zeros(n) for k in ("direct", "assets", "pair", "asset_pair")}
    mixed = np.zeros((n, 16))
    compact = np.zeros_like(mixed)
    for a, b in zip(*cv, strict=True):
        raw = scaled(x, a)
        start = scaled(budget, a)
        win["direct"][b] = expit(raw[b] @ logistic(raw[a], y[a], penalty=100))
        win["assets"][b] = expit(start[b] @ logistic(start[a], y[a], penalty=100))
        win["pair"][b] = (price(raw, a, b, False) * law["full"][b]).sum(1)
        mixed[b] = price(raw, a, b, True)
        win["asset_pair"][b] = (price(start, a, b, False) * law["full"][b]).sum(1)
        compact[b] = price(start, a, b, True)
        for k, r in opts.items():
            tr = risk & a[:, None]
            te = risk & b[:, None]
            w = r[tr]
            u = w.mean(0)
            scale = w.std(0).clip(min=0.025)

            def norm(h, u=u, scale=scale):
                return np.c_[np.ones(len(h)), ((h - u) / scale).clip(-5, 5)]

            coef = logistic(norm(w), lost[tr], penalty=100)
            p[k][te] = expit(norm(r[te]) @ coef)
    assert np.all((mixed > 0) & (mixed < 1))
    assert np.all((compact > 0) & (compact < 1))

    def integrate(law, aux, prices=mixed):
        a, b = aux.T
        prob = np.c_[(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]
        weight = (prob[:, :, None] * law[:, None, :]).reshape(n, 16)
        np.testing.assert_allclose(weight.sum(1), 1)
        return (prices * weight).sum(1)

    for k, v in p.items():
        assert (v[risk] > 0).all() and not v[~risk].any()
        win[k] = integrate(law["full"], v)
    win["swap"] = integrate(law["full"], p["full"][:, ::-1] * risk)
    win["event"] = integrate(law["event"], p["full"])
    win["oracle"] = mixed[np.arange(n), truth + 4 * other]
    win["asset_full"] = integrate(law["full"], p["full"], compact)
    win["asset_static"] = integrate(law["full"], p["static"], compact)
    win["asset_wrong"] = integrate(law["full"], p["wrong"], compact)
    win["asset_earlier"] = integrate(law["full"], p["earlier"], compact)
    win["asset_still"] = integrate(law["full"], p["still"], compact)
    win["asset_event"] = integrate(law["event"], p["full"], compact)
    win["oracle_other"] = integrate(law["full"], lost.astype(float))
    for name, pred in law.items():
        if name.startswith("gpu_"):
            win[name] = integrate(pred, p["full"], compact)
    return win, p


def assess(rows, z, split, win, p):
    y = z["win"].astype(float)
    other = z["lost"].astype(float)
    err = {k: (q - y) ** 2 for k, q in win.items()}
    rr = z["r"]
    ix = np.lexsort((z["j"], z["tick"], rr))
    ids = np.unique(rr[ix], return_index=True)[1]
    first = np.zeros(len(rr), bool)
    first[ix[ids]] = True
    assert first.sum() == 1716
    counts = np.bincount(rr)[rr]
    for task, banks, contrasts in [
        (
            "win",
            err,
            [
                ("pair", "full"),
                ("direct", "full"),
                ("rh_mix", "full"),
                ("rh_compact", "direct"),
                ("rh_direct", "rh_mix"),
                ("assets", "direct"),
                ("direct", "pair"),
                ("rh_mix", "pair"),
                ("static", "full"),
                ("assets", "asset_pair"),
                ("assets", "asset_full"),
                ("asset_pair", "asset_full"),
                ("full", "asset_full"),
                ("rh_mix", "asset_full"),
                ("asset_event", "asset_full"),
                ("asset_static", "asset_full"),
                ("asset_wrong", "asset_full"),
                ("asset_still", "asset_full"),
                ("asset_earlier", "asset_still"),
                ("earlier", "still"),
                ("still", "full"),
                ("wrong", "full"),
                ("event", "full"),
                ("swap", "full"),
                ("full", "oracle_other"),
                ("full", "oracle"),
            ],
        ),
        (
            "outside",
            {k: ((r - other) ** 2).mean(1) for k, r in p.items()},
            [("static", "full"), ("wrong", "full"), ("earlier", "still"), ("still", "full")],
        ),
    ]:
        for tag, w in [("all", np.ones(len(y))), ("first", first), ("later", ~first), ("round", 1 / counts)]:
            mass = w / w.sum()
            dif = np.column_stack([banks[a] - banks[b] for a, b in contrasts])
            stats = intervals(z["frame"], mass, dif)
            for idx, (a, b) in enumerate(contrasts):
                target = y if task == "win" else other.mean(1)
                q = win[b] if task == "win" else p[b].mean(1)
                row = dict(
                    split=split,
                    scope=tag,
                    target=task,
                    model=b,
                    ref=a,
                    n=(w > 0).sum(),
                    score=mass @ banks[b],
                    base=mass @ banks[a],
                    gain=mass @ dif[:, idx],
                    estimated=mass @ q,
                    observed=mass @ target,
                    **{k: v[idx] for k, v in stats.items()},
                )
                rows.append(row)
                if tag in ("all", "first") and b == "full" and a in ("direct", "pair", "rh_mix", "static"):
                    print(
                        split,
                        tag,
                        task,
                        a,
                        b,
                        *[round(row[k], 6) for k in ("base", "score", "gain", "series_low", "series_high")],
                        flush=True,
                    )


def alerts(rows, z, p):
    r = z["r"]
    first_loss = np.where(z["other"][:, None, :] & z["team"], z["lag"][:, None, :], 999).min(2)
    np.testing.assert_array_equal(first_loss <= 128, z["lost"])
    order = np.lexsort((z["j"], z["tick"], r))
    for k in ("static", "full", "wrong", "still"):
        opts = p[k]
        side = opts.argmax(1)
        q = opts.max(1)
        for cut in (0.4, 0.6):
            offered = order[q[order] >= cut]
            ix = offered[np.unique(r[offered], return_index=True)[1]]
            a = side[ix]
            hit = z["lost"][ix, a]
            leads = first_loss[ix, a][hit] - 16
            assert (leads > 0).all()
            observed = hit.mean()
            coverage = len(ix) / len(np.unique(r))
            rows.append(
                dict(
                    split="strict",
                    scope="alert",
                    target="outside",
                    model=k,
                    n=len(ix),
                    estimated=q[ix].mean(),
                    observed=observed,
                    threshold=cut,
                    coverage=coverage,
                    hits=hit.sum(),
                    miss=(~hit).sum(),
                    early=(leads >= 64).sum(),
                    seconds=np.median(leads) / 64,
                )
            )
            if k == "full" and cut == 0.6:
                for true in (True, False):
                    first = ix[hit == true]
                    for j in first[np.argsort(-q[first])[:2]]:
                        h = z["frame"].iloc[j]
                        print(
                            "alert",
                            h.demo,
                            h["round"],
                            z["tick"][j] + 16,
                            z["i"][j],
                            z["j"][j],
                            side[j],
                            round(q[j], 4),
                            first_loss[j, side[j]] - 16,
                            z["win"][j],
                            flush=True,
                        )


def main():
    d, z, args = data()
    print("data", len(z["r"]), "other", z["lost"].sum(0), flush=True)
    features = blocks(z)
    rows = []
    for split, cv in groups(d, z):
        _, law, ref = fit(z, *args, cv)
        value, other = extended(z, features, cv, law)
        value.update(rh_mix=ref["mix_full"], rh_direct=ref["full"], rh_compact=ref["compact"])
        if split == "strict":
            np.testing.assert_allclose(np.mean((z["win"] - ref["mix_full"]) ** 2), 0.150340144, atol=1e-8)
            alerts(rows, z, other)
        assess(rows, z, split, value, other)
    pd.DataFrame(rows).to_csv(OUT / "scoroditevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
