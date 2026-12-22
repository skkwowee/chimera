"""Rhodonite. Can a wounded player escape before the next shot?

Development preplant gun wounds after a full second without an opposing
gun hit on that victim. Both shooter and victim alive at the end of the
hit tick. No future filter at impact. A distinct update experiment
refits all models on the same pairs still alive at +16, with the round
still active and preplant. Fixed endpoint +128 from the wound for both
experiments, all causes through round end. Repeated episodes can overlap.

Primary contrasts fixed before fitting. At impact, does adding enemy
support and wall cover to direct duel mechanics reduce four-way Brier?
Among the +16 survivors, does observing current aim and motion help
beyond fresh resources and shots? A change in probability with time
does not establish intent, causation or player knowledge.

Aperture probes move only the target, at present eye and torso heights.
Both recent motion and hypothetical lateral strafes must clear static
walls. These frozen-reticle probes ignore acceleration and bullet spread.
The team block checks other opposing players' lines into either member
of the duel, through static rays with a smoke proxy and gun readiness.
Wrong reassigns aim, fire and readiness among live non-duel teammates, retaining
actual lines. Reverse changes only target velocity in the aperture block.
At +16 the stale model is refit on exactly the new cohort. Event adds
fresh firing, health, ammunition and alive counts. Tracking adds fresh
pair angles, movement and direct rays. Full adds fresh support and cover.

Forecast victim death then shooter death conditional on victim status,
using only training labels. Additional blocks use one regularized Newton
step. Round prices condition on four realized states on training rows
and integrate predicted joint probabilities on held cases. Oracle is
a hindsight diagnostic. Compact fits a direct model using the same features
as pricing. Mix variants change only the forecast weights at fixed
current prices. Prior_mix uses impact features for both stages. Win refers to the victim's team. Series-based
intervals resample fixed held forecasts. All clocks are spectator-only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from cobaltitecue16 import scaled
from competition16 import degrees
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from irokocue16 import logistic
from peonycue16 import slot
from petalitecue16 import first
from refugeline16 import eye, rays
from ripplegrid16 import read
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from sugilitecue16 import forecast
from tidetail16 import intervals

ID = np.arange(10)


def load():
    t = read()
    d = development()[0]
    with np.load(OUT / "refugegrid-local.npz") as f:
        x = f["x"]
        ix = np.searchsorted(f["off"], [-16, -8, 0, 8, 16])
        np.testing.assert_array_equal(f["off"][ix], [-16, -8, 0, 8, 16])
        v = x[:, ix[2], :, 5] > 0
        u = np.arange(len(v))
        m = v[u, f["i"]] & v[u, f["j"]]
        for k in ["r", "tick", "i", "j"]:
            np.testing.assert_array_equal(t[k], f[k][m])
        t["x"] = x[m][:, ix]
        t["plant"] = f["plant"][m]
        np.testing.assert_array_equal(t["now"], t["x"][:, 2])
    with np.load(OUT / "ripplekit-local.npz") as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(t[k], f[k])
        t["kit"] = f["kit"]
        t["dist"] = f["dist"][..., 0]
    np.testing.assert_array_equal(t["win"], d.win.to_numpy()[t["r"]] == (t["j"] < 5))
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 2] >= 0) & (e[:, 4] == 1) & (e[:, 5] == 2)]
    a, b = np.searchsorted(e[:, 0], [t["r"], t["r"] + 1])
    k = b - a
    row = np.repeat(np.arange(len(a)), k)
    j = np.arange(len(row)) + (a + k - k.cumsum())[row]
    dt = e[j, 1] - t["tick"][row]
    for age in [0, 16]:
        sel = (dt > age - 32) & (dt <= age)
        pos = (row[sel], e[j[sel], 2])
        last = np.full_like(v[m], 64, dtype=int)
        cnt = np.zeros_like(last)
        np.minimum.at(last, pos, age - dt[sel])
        np.add.at(cnt, pos, 1)
        t["age" + str(age)] = last
        t["n" + str(age)] = cnt
    return d, t


def probes(z, frame, cur, prior):
    n = len(cur)
    avail = cur[:, :, 5] > 0
    near = (z["j"][:, None] == ID) | (z["i"][:, None] == ID)
    mask = avail[:, :, None] & near[:, None, :] & (ID[:, None] // 5 != ID // 5)
    bank = clouds(frame)
    sight = np.zeros(mask.shape, bool)
    wall = np.zeros((n, 2, 7), float)
    face = eye(cur)
    body = cur[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * cur[:, :, 11]
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        row, a, b = np.where(mask[idx])
        r = idx[row]
        p = face[r, a]
        q = body[r, b]
        sight[r, a, b] = (clear(scene, p, q) | clear(scene, p, face[r, b])) & ~obscured(bank, r, p, q)
        for h, (src, dst) in enumerate([(z["i"], z["j"]), (z["j"], z["i"])]):
            start = cur[idx, src[idx]]
            target = cur[idx, dst[idx]]
            old = prior[idx, dst[idx]]
            diff = target[:, :2] - start[:, :2]
            side = np.c_[-diff[:, 1], diff[:, 0]]
            side /= np.linalg.norm(side, axis=1, keepdims=True).clip(1)
            vel = target[:, :2] - old[:, :2]
            vel *= 32 / np.linalg.norm(vel, axis=1, keepdims=True).clip(32)
            wall[idx, h, 0] = rays(scene, start, target) / 4
            chest = body[idx, dst[idx]]
            head = face[idx, dst[idx]]
            for k, v in enumerate([48 * side, -48 * side, 2 * vel, -2 * vel, 4 * vel, -4 * vel], 1):
                shift = np.c_[v, np.zeros(len(v), "f")]
                ok = clear(scene, chest, chest + shift) & clear(scene, head, head + shift)
                pose = target.copy()
                pose[:, :3] += shift * ok[:, None]
                wall[idx, h, k] = rays(scene, start, pose) / 4
        del mesh, scene, tri
    return sight, wall


def state(z, age, cur):
    roster = cur[:, :, 5] > 0
    cols = []
    for mask in [roster & z["own"], roster & ~z["own"]]:
        cols.extend([mask.sum(1), (cur[:, :, 5] * mask).sum(1), (cur[:, :, 7] * mask).sum(1)])
    u = np.arange(len(cur))
    for k in [z["j"], z["i"]]:
        x = cur[u, k]
        since = z["age" + str(age)][u, k]
        cols.extend(
            [
                x[:, 5],
                x[:, 5] < 26,
                x[:, 8].clip(0, 8),
                x[:, 8] == 0,
                x[:, 9],
                x[:, 10],
                np.exp(-since / 8),
                z["n" + str(age)][u, k],
            ]
        )
    return np.column_stack(cols)


def design(z, frame, age):
    ix = 2 + age // 8
    u = np.arange(len(frame))
    x = z["x"][:, ix]
    prev = z["x"][:, ix - 1].copy()
    miss = (prev[:, :, 5] <= 0) & (x[:, :, 5] > 0)
    prev[miss] = x[miss]
    recent = np.exp(-z["age" + str(age)] / 8)
    clear_now, g = probes(z, frame, x, prev)
    live = x[:, :, 5] > 0
    role = rotate(live & (z["i"][:, None] != ID) & (z["j"][:, None] != ID))
    ready = live & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    aim = degrees(x)
    last = degrees(prev)
    motion = np.linalg.norm(x[:, :, :2] - prev[:, :, :2], axis=-1)
    pose = []
    team = []
    wrong = []
    roof = []
    coast = []
    reverse = []
    for h, (a, b) in enumerate([(z["i"], z["j"]), (z["j"], z["i"])]):
        one = x[u, a]
        two = x[u, b]
        error = aim[u, a, b]
        precise = np.exp(-error / 3)
        delta = eye(two) - eye(one)
        yaw, pitch = np.deg2rad(one[:, 3:5]).T
        ray = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        depth = (ray * delta).sum(1)
        head = np.exp(-np.linalg.norm(delta - depth[:, None] * ray, axis=1) / 15) * (depth > 0)
        lock = clear_now[u, a, b] * np.maximum(precise, head)
        pose.extend(
            [
                lock,
                head,
                precise,
                np.exp(-error / 20),
                np.exp(-last[u, a, b] / 8),
                clear_now[u, a, b],
                g[:, h, 0],
                motion[u, a],
                one[:, 11],
                lock * ready[u, a],
                lock * recent[u, a],
            ]
        )
        ground = g[:, h]
        base = ground[:, 0]
        roof.extend([ground[:, 1:3].min(1), ground[:, 1:3].max(1), base - ground[:, 1:3].min(1)])
        for dest, k in [(coast, 3), (reverse, 4)]:
            dest.extend([ground[:, k], ground[:, k + 2], lock * ground[:, k]])
        d = np.linalg.norm(x[:, :, :3] - two[:, None, :3], axis=-1)
        allies = live & (a[:, None] != ID) & (a[:, None] // 5 == ID // 5)
        aligned = np.exp(-aim[u, :, b] / 8)
        linked = allies & clear_now[u, :, b]
        near = np.exp(-d / 660) * allies
        roof.extend([near.max(1), linked.sum(1)])
        for dest, index in [(team, np.broadcast_to(ID, role.shape)), (wrong, role)]:
            act = aligned[u[:, None], index]
            armed = ready[u[:, None], index]
            fire = recent[u[:, None], index]
            facing = linked * act
            dest.extend(
                [
                    (near * act).max(1),
                    facing.max(1),
                    (facing * armed).max(1),
                    (facing * fire).max(1),
                    (linked * fire).max(1),
                    (facing * armed * (motion[u[:, None], index] < 10)).max(1),
                ]
            )
    return {
        k: np.column_stack(v)
        for k, v in dict(pose=pose, team=team, wrong=wrong, roof=roof, coast=coast, reverse=reverse).items()
    }


def context(z):
    n = len(z["r"])
    u = np.arange(n)
    tr = z["dist"]
    held = z["kit"][:, :, 0] > 0
    x = z["now"]
    live = x[:, :, 5] > 0
    access = np.exp(-tr / 1000) * live[:, None, :]
    t = access[:, :, :5].sum(2)
    ct = access[:, :, 5:].sum(2)
    near = (access * held[:, None, :]).sum(2)
    pressure = ((t - ct) * near).sum(1)
    sign = 2 * (z["j"] < 5) - 1
    time = (z["tick"] - z["start"]) / 64
    urgent = np.exp((time - 115) / 25)
    resources = [
        z["state"][:, [2, 3, 12, 13]],
        sign * urgent,
        urgent,
        sign * pressure,
        sign * urgent * near.max(1),
        sign * held.any(1),
        time,
    ]
    extra = []
    for p in [z["i"], z["j"]]:
        kit = z["kit"][u, p]
        resources.extend([held[u, p], kit[:, 11], x[u, p, 6]])
        extra.append(kit[:, 12, None] == np.arange(1, 7))
    local = np.log1p(np.linalg.norm(x[u, z["i"], :3] - x[u, z["j"], :3], axis=-1))
    return np.column_stack(resources), np.column_stack([local, z["dmg"], *extra, z["utility"]])


def groups(d, z):
    frame = z["frame"]
    _, idx, group = np.unique(frame.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    demo = z["r"][idx]
    arena = frame["map"].to_numpy()[idx]
    plan = dict(
        strict=list(partners(d, demo, 0, "both", True)),
        teams=list(partners(d, demo, 0, "both", False)),
        maps=[(arena != k, arena == k) for k in np.unique(arena)],
    )
    for split, pairs in plan.items():
        cv = tuple(np.stack(w) for w in zip(*[(a[group], b[group]) for a, b in pairs], strict=True))
        assert (cv[1].sum(0) == 1).all()
        yield split, cv


def fit(z, base, forms, pricing, previous, cv):
    loss = z["pair"] <= 128
    v, s = loss.T
    won = z["win"]
    label = v + 2 * s
    actual = np.eye(4)[label]
    _, p = forecast(base, forms, dict(v=v, win=won), cv)
    conditional = []
    for down in [False, True]:
        _, g = forecast(base, forms, dict(s=s), (cv[0] & (v == down), cv[1]))
        conditional.append(g["s"])
    law = {}
    prices = np.zeros_like(actual)
    prior = np.zeros_like(actual)
    direct = np.zeros(len(actual))
    for a, b in zip(*cv, strict=True):
        raw = scaled(pricing, a)
        direct[b] = expit(raw[b] @ logistic(raw[a], won[a], penalty=100))
        if previous is not None:
            old = scaled(previous, a)
            coef = logistic(np.c_[old[a], 3 * actual[a]], won[a], penalty=100)
            prior[b] = expit((old[b] @ coef[:-4])[:, None] + 3 * coef[-4:])
        beta = logistic(np.c_[raw[a], 3 * actual[a]], won[a], penalty=100)
        prices[b] = expit((raw[b] @ beta[:-4])[:, None] + 3 * beta[-4:])
    assert (prices > 0).all()
    for name, t in p["v"].items():
        left, right = (q[name] for q in conditional)
        law[name] = np.c_[(1 - t) * (1 - left), t * (1 - right), (1 - t) * left, t * right]
    v = law["full"][:, [1, 3]].sum(1)
    s = law["full"][:, 2:].sum(1)
    law["independent"] = np.c_[(1 - v) * (1 - s), v * (1 - s), (1 - v) * s, v * s]
    win = dict(p["win"], compact=direct)
    if previous is not None:
        win["prior_mix"] = (law["raw"] * prior).sum(1)
    for k, g in law.items():
        win["mix_" + k] = (g * prices).sum(1)
    win["oracle"] = (actual * prices).sum(1)
    win["swap"] = (law["full"][:, [0, 2, 1, 3]] * prices).sum(1)
    return actual, law, win


def setup(z, age, old, detail):
    b, local = context(z)
    resource = state(z, 0, z["now"])
    prior = np.c_[b, local, resource, old["pose"]]
    current = detail
    add = np.empty((len(b), 0))
    forms = {}
    previous = None
    if age:
        previous = np.c_[b, resource, local[:, 0:2], old["pose"][:, [0, 5, 11, 16]], old["team"][:, [1, 7]]]
        prior = np.c_[prior, old["team"], old["roof"], old["coast"]]
        fresh = state(z, 16, z["x"][:, 4])
        forms["event"] = fresh
        add = np.c_[fresh, current["pose"]]
        forms["track"] = add
        forms["pair_only"] = current["pose"]
        resource = fresh
    roof = np.c_[add, current["roof"]]
    forms["cover_only"] = np.c_[add, current["roof"][:, [0, 1, 2, 5, 6, 7]]]
    forms["presence_only"] = np.c_[add, current["roof"][:, [3, 4, 8, 9]]]
    advance = np.c_[roof, current["coast"]]
    forms.update(
        static=roof,
        advance=advance,
        no_motion=np.c_[roof, current["team"]],
        reverse=np.c_[roof, current["reverse"], current["team"]],
        wrong=np.c_[advance, current["wrong"]],
        full=np.c_[advance, current["team"]],
    )
    value = np.c_[b, resource, local[:, 0:2], current["pose"][:, [0, 5, 11, 16]], current["team"][:, [1, 7]]]
    return prior, forms, value, previous


def assess(rows, age, split, z, actual, law, win):
    base = [
        ("raw", "full"),
        ("raw", "static"),
        ("static", "advance"),
        ("advance", "full"),
        ("wrong", "full"),
        ("no_motion", "full"),
        ("reverse", "full"),
        ("independent", "full"),
    ]
    ref = "track" if age else "raw"
    base += [(ref, "cover_only"), (ref, "presence_only"), ("presence_only", "static"), ("cover_only", "static")]
    if age:
        base += [("raw", "event"), ("event", "track"), ("event", "full"), ("track", "full"), ("raw", "pair_only")]
    y = z["win"]
    pair = z["pair"] <= 128
    for target in ["joint", "wounded", "shooter", "both", "win"]:
        pairs = base.copy()
        if target == "joint":
            err = {k: np.sum((p - actual) ** 2, 1) for k, p in law.items()}
        elif target == "win":
            err = {k: (p - y) ** 2 for k, p in win.items()}
            pairs = [x for x in pairs if x[0] != "independent"]
            if age:
                pairs.extend([("prior_mix", "mix_full"), ("mix_event", "mix_full"), ("mix_track", "mix_full")])
            pairs.extend(
                [
                    ("compact", "mix_full"),
                    ("mix_advance", "mix_full"),
                    ("mix_wrong", "mix_full"),
                    ("mix_independent", "mix_full"),
                    ("raw", "mix_full"),
                    ("full", "mix_full"),
                    ("mix_raw", "mix_full"),
                    ("mix_full", "oracle"),
                    ("swap", "mix_full"),
                ]
            )
        else:
            ref = pair[:, 0] if target == "wounded" else pair[:, 1] if target == "shooter" else pair.all(1)
            cols = [1, 3] if target == "wounded" else [2, 3] if target == "shooter" else [3]
            err = {k: (p[:, cols].sum(1) - ref) ** 2 for k, p in law.items()}
            pairs = [(a, b) for a, b in pairs if a != "independent" and (b == "full" or b == "track")]
        diff = np.column_stack([err[a] - err[b] for a, b in pairs])
        ci = intervals(z["frame"], np.full(len(y), 1 / len(y)), diff)
        for h, (a, b) in enumerate(pairs):
            row = dict(
                split=split,
                age=age,
                target=target,
                n=len(y),
                reference=a,
                model=b,
                base=err[a].mean(),
                brier=err[b].mean(),
                gain=diff[:, h].mean(),
                **{k: v[h] for k, v in ci.items()},
            )
            rows.append(row)
            if (a, b) in [
                ("raw", "full"),
                ("advance", "full"),
                ("event", "track"),
                ("full", "mix_full"),
                ("mix_full", "oracle"),
            ] and (target == "joint" or (target == "win" and split == "strict")):
                print(
                    split,
                    age,
                    target,
                    len(y),
                    a,
                    b,
                    *[round(row[k], 6) for k in ["base", "brier", "series_low", "series_high"]],
                    flush=True,
                )


def run(rows, d, z, age, old, detail):
    args = setup(z, age, old, detail)
    for name, cv in groups(d, z):
        actual, law, win = fit(z, *args, cv)
        assess(rows, age, name, z, actual, law, win)
        if name == "strict":
            calls(rows, z, age, actual, law, win)


def calls(rows, z, age, actual, law, win):
    q = np.arange(len(actual))
    for c, name, cut in [(0, "both_live", 0.60), (1, "finish", 0.65), (2, "escape", 0.45), (3, "mutual", 0.25)]:
        yes = actual[:, c] == 1
        lead = np.where(c == 3, z["pair"].max(1), z["pair"].min(1)) - age
        for key in ["raw", *(["event", "track"] if age else []), "advance", "full"]:
            p = law[key][:, c]
            call = first(z, p, cut)
            if not len(call):
                continue
            success = call[yes[call]]
            victim = z["j"]
            shooter = z["i"]
            direct = (z["killer"][q, victim] == shooter) if c == 1 else (z["killer"][q, shooter] == victim)
            rows.append(
                dict(
                    split="strict",
                    age=age,
                    target="call_" + name,
                    model=key,
                    n=len(call),
                    threshold=cut,
                    expected=p[call].sum(),
                    events=len(success),
                    early=(lead[success] >= 64).sum() if c else None,
                    direct=direct[success].sum() if c in [1, 2] else None,
                    won=z["win"][success].sum(),
                    rounds=len(np.unique(z["r"])),
                    positive=yes.sum(),
                )
            )
            if key == "full" and c == 2:
                ref = law["event" if age else "advance"][:, c]
                rank = (p - ref) + 0.15 * (lead >= 64)
                for hit in [True, False]:
                    use = call[yes[call] == hit]
                    for idx in use[np.argsort(-rank[use])[: 3 if hit else 1]]:
                        rec = z["frame"].iloc[idx]
                        print(
                            "case",
                            age,
                            hit,
                            rec.demo,
                            rec["round"],
                            z["r"][idx],
                            z["tick"][idx],
                            slot(shooter[idx]),
                            slot(victim[idx]),
                            z["pair"][idx],
                            slot(z["killer"][idx, shooter[idx]]),
                            round(p[idx], 3),
                            round(ref[idx], 3),
                            round(win["mix_full"][idx], 3),
                            int(z["win"][idx]),
                            flush=True,
                        )


def main():
    rows = []
    d, z = load()
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] - z["start"]) / 64
    old = design(z, frame, 0)
    run(rows, d, z | dict(frame=frame), 0, old, old)
    keep = (z["pair"] > 16).all(1) & (z["remaining"] > 16) & (z["tick"] + 16 < z["plant"])
    now = z["x"][:, 4, :, 5] > 0
    expected = (z["now"][:, :, 5] > 0) & (z["lag"] > 16)
    missing = (now != expected).any(1)
    print("unavailable", int((keep & missing).sum()), flush=True)
    keep &= ~missing
    z = {k: v[keep] for k, v in z.items()}
    old = {k: v[keep] for k, v in old.items()}
    frame = frame.loc[keep].reset_index(drop=True)
    frame["seconds"] += 0.25
    update = design(z, frame, 16)
    run(rows, d, z | dict(frame=frame), 16, old, update)
    pd.DataFrame(rows).to_csv(OUT / "rhodonitecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
