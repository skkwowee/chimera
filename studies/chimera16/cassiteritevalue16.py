"""Cassiterite. Who can take a return angle without exposing another lane?

Primary: Shelter vs Lazulite Blend, round-balanced later T-win Brier
on held development series. Also assess which helper is most likely to
intervene given an actual future gun kill. Only the latter conditional
audit uses the actual pair at scoring time. No future identity in any
winner prediction. Assumes spectator access to both sides' state.

Compare standing or stepping 64 or 144 units laterally, relative to
current yaw. Require clear torso and eye paths to the shifted position
and a clear smoke-adjusted line from there to the potential shooter.
Discount a line if another ready, unflashed rival, looking toward
that endpoint, also has a line on it. Use the same shifted endpoint
for both risks. Hold opponents and smoke fixed. This is a proxy for
geometric availability, not traversability, awareness or intent.

Use the strongest potential ally excluding the hypothetical victim.
Aggregate over all candidate victims with their current and projected
threats. Price the extra forecast of the signed first opposing gun kill
with its killer surviving three seconds from the read (or earlier end)
using Cerussite's training-only residual method. Missing or ambiguous
first gun kills have zero target. Return instead prices the side that
executes a trade, Net uses eventual net loss over the same interval.
Compare unpenalized access, standing, asynchronous (least danger across
different accessible positions), reassigned rival, and range. Direct
updates the win target without an intermediate tactical outcome.

Trade: a distinct live teammate of the victim kills the gun killer with a
firearm strictly later, within 96 ticks of it and before or at +192, and
lives through that tick. Clean additionally requires helper survival
through +192. Compare accuracy assigning the helper among at least two
live alternatives at the read, allowing fractional credit for a tie.
Only these retrospective ranks use actual opener identities. Series
intervals resample fixed forecasts. No independent confirmation.

Secondary: fit the probability of a trade conditional on a hypothetical
opening pair, pooling only realized first pairs from the training fold.
Reach includes proximity to the killer and victim. Project adds projected
aim, Peek adds shifted access without third-party pressure and Protected
adds access discounting that pressure. Swap sends the return angle to
the wrong target. Grade conditional forecasts on actual pairs, including
the subset whose gun kill took at least half a second. For the separate
win test never condition on held identities: average over all possible
pairs, weighted by normalized projected aim squared, with probability
of any encounter fixed at one half. Estimate a generic trade price in
training with a logistic win model adjusted for material and shooter side.
Add only the incremental price compared with Reach, unchanged postplant.
Any_trade evaluates absolute preplant trade probability over all reads
including none; one half times conditional score averaged over pairs.
Plausible branch weights are heuristic. Early given uses gun kills in
the first 31 ticks, defined strictly after forecasting.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from benitoiterays16 import RAYS, TIMES
from cerussitevalue16 import auxiliary
from gapfresh16 import rotate
from garnetcue16 import stats
from inletrole16 import fit, intercept
from lazulitevalue16 import (
    OUT,
    SPLIT,
    damage,
    danger,
    development,
    features,
    labels,
    lanes,
    lanescores,
    overlap,
    prepare,
    probe,
    report,
    rounds,
    run,
    saved,
    targets,
)
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import SHIFTS, clouds, obscured


def cast(fr, x):
    live = x[:, :, 5] > 0
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], 2)
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    torso = x[:, :, :3].copy()
    torso[:, :, 2] += 45 - 14 * x[:, :, 11]
    n = len(x)
    bank = clouds(fr)
    slot = np.arange(10)
    oppose = slot[:, None] // 5 != slot // 5
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    shifts = np.r_[0, SHIFTS]
    out = np.zeros((n, 10, 10, len(shifts)), "f")
    risk = np.zeros_like(out)
    room = np.zeros((n, 10, len(shifts)), bool)
    for m, ix in fr.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, i = np.where(live[ix])
        s = ix[a]
        for k, shift in enumerate(shifts):
            motion = shift * side[s, i]
            ok = np.ones(len(s), bool)
            if shift:
                ok = clear(scene, eye[s, i], eye[s, i] + motion) & clear(scene, torso[s, i], torso[s, i] + motion)
            room[s, i, k] = ok
            t, j = np.where(ok[:, None] & oppose[i] & live[s])
            r, b = s[t], i[t]
            start = eye[r, b] + motion[t]
            body = torso[r, b] + motion[t]
            end = eye[r, j]
            chest = torso[r, j]
            forward = clear(scene, start, end)
            back = (forward | clear(scene, end, body)) & ~obscured(bank, r, end, body)
            front = (forward | clear(scene, start, chest)) & ~obscured(bank, r, start, chest)
            dx = chest - start
            dy = body - end
            look = (dx * face[r, b]).sum(1) / np.linalg.norm(dx, axis=1).clip(1)
            danger = (dy * face[r, j]).sum(1) / np.linalg.norm(dy, axis=1).clip(1)
            focus = 0.15 + 0.85 * look.clip(0, 1) ** 6
            out[r, b, j, k] = front * focus * (0.25 + 0.75 * ready[r, b]) / (1 + abs(shift) / 190)
            risk[r, b, j, k] = back * (danger > 0.60) * ready[r, j] * (0.5 + 0.5 * danger.clip(0, 1) ** 4)
        del scene, mesh, tri
    return out, risk, room


def measure(z, u, data, fr):
    x, _, live, *_ = data
    n = len(u)
    idx = np.arange(n)
    shifts, risk, room = cast(fr.reset_index(drop=True).assign(seconds=z["time"][u]), x)
    # For each hypothetical opponent j omit its own counter-angle.
    spread = (risk.sum(2, keepdims=True) - risk).clip(0, 1)
    exposure = np.where(room[:, :, None, :], spread, 1).min(3)
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 600)
    real = (shifts * (1 - 0.95 * spread)).max(3)
    peer = rotate(live)
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"][u], z["tick"][u])
        q = f["rays"][u].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[idx[:, None], z["order"][u, ::5] // 5]
    focus = (q[..., 0] * (1 - q[..., 1]) * (0.2 + 0.8 * q[..., 2]) / (1 + np.asarray(TIMES) / 40)).max(-1)
    aim = np.zeros((n, 10, 10))
    aim[:, :5, 5:] = focus[:, 0]
    aim[:, 5:, :5] = focus[:, 1]
    attacks = dict(
        route=real,
        open=shifts.max(3),
        standing=shifts[..., 0] * (1 - 0.95 * spread[..., 0]),
        async_safe=shifts.max(3) * (1 - 0.95 * exposure),
        range_only=near,
        aim=aim,
        wrong=real[idx[:, None, None], np.arange(10)[None, :, None], peer[:, None, :]],
    )
    slot = np.arange(10)
    valid = (slot[:, None] // 5 != slot // 5) & live[:, :, None] & live[:, None, :]
    danger = valid * (aim + 0.1 * near) / (1 + 2 * aim.swapaxes(1, 2))
    blocks = {}
    members = {}
    for name, b in attacks.items():
        # i shoots j. k (same team as j) may line up a return at i.
        coverage = b * valid
        if name != "range_only":
            coverage += 0.10 * near * valid
        members[name] = coverage
        first = coverage.argmax(1)
        best = np.partition(coverage, -2, axis=1)[:, -2:]
        avail = np.where(first[:, :, None] == slot, best[:, 0, :, None], best[:, 1, :, None])
        support = danger * avail
        vulnerable = danger / (1 + 3 * avail)

        def pool(a):
            hit = a.max(1).reshape(n, 2, 5)
            return np.c_[hit.sum(2), hit.max(2)]

        blocks[name] = np.c_[pool(support), pool(vulnerable), pool(support * (x[:, None, :, 5] < 40))]
    return blocks, members


def trades(z, u, stage, lag, shooter, data, members, fr, rows):
    n = len(u)
    idx = np.arange(n)
    source = z["killer"][u]
    dead = z["dead"][u]
    i = shooter.clip(max=9)
    j = np.where(source < 10, dead, 999).argmin(1)
    k = source[idx, i]
    tick = dead[idx, i]
    survives = dead[idx, k.clip(max=9)]
    eligible = data[2] & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    trade = (stage > 2) & (k < 10) & (k != j) & (tick > lag) & (tick <= lag + 96) & (survives > tick)
    assert eligible[idx[trade], k[trade]].all()
    usable = trade & (eligible.sum(1) >= 2)
    clean = usable & (survives > 192)
    score = {}
    for name, access in members.items():
        a = access[idx, :, i]
        winner = eligible & (a == np.where(eligible, a, -1).max(1, keepdims=True))
        score[name] = winner[idx, k.clip(max=9)] / winner.sum(1).clip(1)
    print("trades", trade.sum(), usable.sum(), clean.sum(), flush=True)
    for scope, sel in [("helper", usable), ("delay", usable & (tick >= 64)), ("clean", clean)]:
        for ref in members:
            if ref == "route":
                continue
            delta = score["route"][sel] - score[ref][sel]
            rows.append(
                dict(
                    split="conditional",
                    scope=scope,
                    model="shelter",
                    ref=ref,
                    n=sel.sum(),
                    score=score["route"][sel].mean(),
                    base=score[ref][sel].mean(),
                    gain=delta.mean(),
                    **stats(fr[sel], delta),
                )
            )
    return np.where(trade, np.where(i < 5, -1.0, 1.0), 0.0)


def scenarios(data, members, z, u, stage, shooter, post):
    x, _, live, *_ = data
    row = np.arange(len(live))
    slot = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5) & ~post[:, None, None]
    r, i, j = np.nonzero(valid)
    victim = np.where(z["killer"][u] < 10, z["dead"][u], 999).argmin(1)
    actual = (stage[r] > 0) & (i == shooter[r]) & (j == victim[r])
    assert actual.sum() == np.sum((stage > 0) & ~post)
    count = live.reshape(len(live), 2, 5).sum(2)
    aim = members["aim"]
    weight = aim[r, i, j] ** 2 / (1 + aim[r, j, i] * 2)
    weight *= 0.5 / np.bincount(r, weights=weight, minlength=len(row))[r]
    side = np.where(i < 5, 1.0, -1.0)
    base = np.c_[
        side,
        count[r, i // 5],
        count[r, j // 5],
        x[r, i, 5] / 100,
        x[r, j, 5] / 100,
        x[r, i, 7] / 4000,
        x[r, j, 7] / 4000,
        aim[r, i, j],
        aim[r, j, i],
        members["range_only"][r, i, j],
    ]
    candidate = (slot != j[:, None]) & live[r] & (slot // 5 == j[:, None] // 5)
    dist = np.exp(-np.linalg.norm(x[r, :, :3] - x[r, j, None, :3], axis=2) / 600)

    def agg(mat):
        a = mat * candidate
        return np.c_[a.max(1), a.sum(1)]

    nearby = members["range_only"][r, :, i]
    reach = np.c_[base, agg(dist), agg(nearby), agg(np.maximum(dist, nearby))]
    projected = np.c_[reach, agg(aim[r, :, i])]
    arms = dict(reach=reach, project=projected)
    for name, key in [("peek", "open"), ("protected", "route"), ("swap", "wrong")]:
        arms[name] = np.c_[projected, agg(members[key][r, :, i])]
    return r, actual, weight, side, arms


def apply_scenarios(bank, z, u, s, p, fr, rows, lag, y, material, trade):
    r, actual, weight, side, arms = bank
    a = np.flatnonzero(actual)
    sub = r[a]
    observed = (trade[sub] != 0).astype(float)
    out = {key: np.zeros(len(y)) for key in arms}
    cond = {key: np.full(len(sub), np.nan) for key in arms}
    event = {key: np.zeros(len(y)) for key in arms}
    for tr, te in zip(*z[s], strict=True):
        t, v = tr[u[sub]], te[u[sub]]
        train = a[t]
        test = np.flatnonzero(te[u[r]])
        mask = actual[test]
        assert np.array_equal(test[mask], a[v])
        b = material[sub[t]]
        b = intercept((b - b.mean(0)) / b.std(0).clip(0.05))
        coef = fit(np.c_[b, side[train], trade[sub[t]]], y[sub[t]], 90)
        value = expit(-coef[-2] + coef[-1]) - expit(-coef[-2])
        for key, arr in arms.items():
            x = arr[train]
            mu = x.mean(0)
            sd = x.std(0).clip(0.05)
            beta = fit(intercept((x - mu) / sd), observed[t], 55)
            prob = expit(beta[0] + ((arr[test] - mu) / sd) @ beta[1:])
            prob = np.where(arr[test, 2] < 2, 0, prob)
            cond[key][v] = prob[mask]
            event[key] += np.bincount(r[test], weights=weight[test] * prob, minlength=len(y))
            out[key] += np.bincount(r[test], weights=-side[test] * weight[test] * prob * value, minlength=len(y))
    assert np.isfinite(list(cond.values())).all()
    for key in arms:
        if key != "reach":
            p[key] = (p["blend"] + out[key] - out["reach"]).clip(0, 1)
    pre = np.bincount(r, minlength=len(y)) > 0
    for key in ("reach", "project", "peek", "swap"):
        report(rows, s, "any_trade", pre, "protected", key, event, (trade != 0).astype(float), fr)
    for tag, sel in [
        ("given", np.ones(len(sub), bool)),
        ("given_late", lag[sub] >= 32),
        ("given_early", lag[sub] < 32),
    ]:
        for key in ("reach", "project", "peek", "swap"):
            report(rows, s, tag, sel, "protected", key, cond, observed, fr.iloc[sub])


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    blocks = overlap(z, u, data)
    blocks.update(lanescores(z, u, data))
    stage, lag, shooter = labels(z, u)
    net = damage(z, u, data[0])
    groups = dict(first=first, all=np.ones(len(u), bool), later=~first)
    rows = []
    r = z["r"][u]
    print("sizes", len(u), first.sum(), (~first & ~post).sum(), (net[:, 1] != 0).sum(), flush=True)
    extra, members = measure(z, u, data, fr)
    trade = trades(z, u, stage, lag, shooter, data, members, fr, rows)
    bank = scenarios(data, members, z, u, stage, shooter, post)
    direction = np.where(stage == 1, 1.0, np.where(stage == 2, -1.0, 0.0))
    signed = np.c_[direction, trade, net[:, 0]]
    print("events", np.sum(abs(signed[~post]), axis=0), flush=True)
    for s in SPLIT:
        p, _ = run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage, net)
        if s == "strict":
            assert abs(((y[~first] - p["blend"][~first]) ** 2).mean() - 0.1150159) < 1.0e-7
        out, law = auxiliary(z, u, s, prepared, coarse, blocks, extra, signed, y, p["blend"])
        out["shelter"] = out.pop("route")
        out["return"] = out.pop("quick")
        law["shelter"] = law.pop("route")
        p.update(out)
        apply_scenarios(bank, z, u, s, p, fr, rows, lag, y, prepared[4]["material"], trade)
        for tag, mask in groups.items():
            if tag != "all":
                print(
                    s,
                    tag,
                    {key: round(float(((p[key][mask] - y[mask]) ** 2).mean()), 8) for key in ["blend", *out]},
                    flush=True,
                )
            pairs = [
                ("shelter", k)
                for k in (
                    "blend",
                    "arrival",
                    "split",
                    "direction",
                    "open",
                    "async_safe",
                    "standing",
                    "wrong",
                    "range_only",
                    "aim",
                    "return",
                    "net",
                    "direct",
                )
            ]
            pairs.extend((k, "blend") for k in ("open", "net", "return", "direct"))
            pairs.extend(("protected", k) for k in ("project", "peek", "swap", "blend"))
            for key, ref in pairs:
                report(rows, s, tag, mask, key, ref, p, y, fr)
                if tag != "first":
                    rounds(rows, s, mask, "round_" + tag, p, key, ref, y, fr, r)
            if tag == "all":
                continue
            for j, kind in enumerate(["survive", "trade", "loss"]):
                measures = {k: b[:, j] for k, b in law.items()}
                for ref in ("base", "open", "standing", "wrong", "range_only", "aim"):
                    report(rows, s, kind + "_" + tag, mask & ~post, "shelter", ref, measures, signed[:, j], fr)
        if s == "strict":
            for sign in (1, -1):
                k = np.argmax(
                    np.where(~first & ~post & (lag >= 32) & (stage > 0), sign * (p["shelter"] - p["blend"]), -1)
                )
                print(
                    fr.iloc[k][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[k]],
                    lag[k],
                    shooter[k],
                    stage[k],
                    y[k],
                    net[k],
                    {j: round(float(p[j][k]), 5) for j in ["open", "shelter", "blend"]},
                    {j: np.round(law[j][k], 4).tolist() for j in ["base", "shelter"]},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "cassiteritevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
