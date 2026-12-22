"""Iris. Is the near-site defender busy fighting a different attacker?

Primary before scoring. Strict transfer T-win Brier on preplant firearm
kill clocks with a living C4 holder. Apply the full minus shared branch
probability change to Gentian Combined from Heather. Recompute all branch
models inside each legal training fold, using held Combined only at test.
Refits are separate but overlap. No reserves used. The risk set uses only
information known at the kill. No later carrier, casualties or plant
reports enter prediction. Each clock has equal weight. Bootstrap intervals
resample series with fixed forecasts, not refitting or researcher choices.

At the kill choose the site by the carrier's shorter directed radar
distance and the living CT with least route distance there. Ties use slot
order. Score three binary outcomes by eight seconds. First the current
carrier dies, then this defender dies conditional on carrier fate, then
the team plants conditional on both fates. Death must be strictly before
plant. The eight-state factorization is statistical, not event order.
A later T plant may come from a different carrier. Force the terminal
outcome when a sole survivor dies before a plant. Win prices are common
across arms and depend on the current shared tactical context and branch.

Shared includes the C4 location, site pressure, current equipment, clock,
side, roster, gun contact and player health summaries. Named adds threats
to the two key players and their own resources. Full includes other Ts
engaging the defender. Wrong assigns the extra features of different
living teammates if present. Earlier uses the same slots with lagged
pressure. Named excludes distractions. Silent excludes
the extra cue terms. Coarse is the pressure-only odds shift when using
current team data without branching. First is first eligible clock per
round. Multiple keeps rounds with alternatives to both chosen actors.

The firearm and step signals are recorded weapon_fire and player_sound
step events. Distances use poses 16 ticks before cutoff. Turns in that
quarter second are related only to cues at or before that older pose.
These are rough proximity proxies, not evidence of hearing, intent,
perception or the cause of a change in the forecast. A missing message
counts as absent. Current view is an approximate potential line only.

After the held comparisons, examine the late 90s split across all
development panels. Gate adopts Full only there. Urgent weights its
shift by a smooth 12s deadline margin after approximate site arrival
and planting. These variants are exploratory given the selected timing.

Separate guard audit uses direct guard death logits for all arms. Plain
uses Silent plus the CT's own two prior fire and step flags and current
killer role. Fire and Foot add one kind of C4 team cue, Cue both. Static
omits terms involving the CT's turn. Distant removes the radius condition.
Old shifts cue messages 32 ticks earlier while retaining motion estimates.
Rotate reassigns emission flags among living attackers, not positions.
Each control refits. First 50% Cue alert per round uses the same clocks
under Plain. Lead is measured on hits only. A guard death may be unrelated
to the C4 approach. No future label is used to select a threshold crossing.

Exploratory confounding audit after inspecting the two cue types.
Move adds range, local numbers, speed, proximity change, guard speed,
and nearby moving attackers, using the same two poses as Turn. Step
adds only local T step-message and related turn terms to Move. Mismatch
reassigns those reports to a cyclic live teammate, refitting. Match
availability is determined by survival at the forecast, not at cue time.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gentianvalue16 import CACHE, ITEM, OUT, design, development, evaluate, first, fit, folds, ground, intercept, read
from grovegrid16 import routes
from scipy.special import expit


def setup():
    z = read()
    ground(z)
    d = development()[0]
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant = np.full(len(d), np.inf)
        plant[f["r"]] = f["tick"]
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        item = f["fields"]
    tick = z["tick"]
    pre = np.flatnonzero((z["remaining"] > 0) & (tick < plant[z["r"]]))
    held = item[pre, :, 0] & (z["x"][pre, 1, :, 5] > 0)
    assert not held[:, 5:].any() and held.sum(1).max() == 1
    use = held.any(1)
    k = pre[use]
    carrier = held[use].argmax(1)
    x = z["x"][k].astype(float)
    live = x[:, 1, :, 5] > 0
    r = z["r"][k]
    length = routes(d, r, x)
    row = np.arange(len(k))
    site = length[row, 1, carrier].argmin(1)
    here = length[row, 1, :, site]
    guard = 5 + np.where(live[:, 5:], here[:, 5:], np.inf).argmin(1)
    assert live[row, guard].all()
    with np.load(CACHE) as f:
        z["ids"] = f["codes"]
        z["overlap"] = f["overlap"]
    z.update(
        d=d,
        original=z["kills"][pre],
        use=use,
        k=k,
        c=carrier,
        g=guard,
        live=live,
        length=length,
        site=site,
        item=item[k],
        plant=plant[r] - tick[k],
    )
    return z


def observations(z):
    k = z["k"]
    r = z["r"][k]
    tick = z["tick"][k]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    start, end = np.searchsorted(ev[:, 0], [r, r + 1])
    signals = np.zeros((len(k), 10, 2), bool)
    older = np.zeros_like(signals)
    death = np.full((len(k), 10), 999999)
    for a, (b, c) in enumerate(zip(start, end, strict=True)):
        _, t, i, j, gun, kind, _ = ev[b:c].T
        lag = t - tick[a]
        early = (lag >= -47) & (lag <= -16) & (i >= 0)
        signals[a, i[early & (kind == 2) & (gun == 1)], 0] = True
        signals[a, i[early & (kind == 3)], 1] = True
        before = (lag >= -79) & (lag <= -48) & (i >= 0)
        older[a, i[before & (kind == 2) & (gun == 1)], 0] = True
        older[a, i[before & (kind == 3)], 1] = True
        future = (
            (kind == 1) & (j >= 0) & (lag > 0) & (lag <= 512) & (lag < z["plant"][a]) & (lag <= z["remaining"][k[a]])
        )
        np.minimum.at(death[a], j[future], lag[future])
    row = np.arange(len(k))
    z["outcome"] = np.c_[death[row, z["c"]] <= 512, death[row, z["g"]] <= 512, z["plant"] <= 512].astype(float)
    z.update(signals=signals, older=older, guardtime=death[row, z["g"]] / 64.0)
    print("held, role loss and plant", len(k), z["outcome"].sum(0), flush=True)


def features(z):
    k = z["k"]
    row = np.arange(len(k))
    c = z["c"]
    g = z["g"]
    live = z["live"]
    x = z["x"][k].astype(float)
    path = z["length"]
    site = z["site"]
    here = path[row, 1, :, site]
    other = path[row, 1, :, 1 - site]
    move = ((path[row, 0, :, site] - here) / 62.5).clip(-1, 1)
    gear = (z["weapon"][k] != "") & (x[:, :, :, 8] > 0) & (x[:, :, :, 9] == 0)
    link = z["geom"][k].astype(float)
    rivals = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    aim = (
        (0.5 * link[..., 6] + 0.25 * link[..., 3] + 0.25 * link[..., 7])
        * rivals[:, None]
        * (0.25 + 0.75 * gear[:, :, :, None])
    )

    def teams(a):
        return (a * live).reshape(len(k), 2, 5).sum(2)

    qty = teams(live)
    z["qty"] = qty
    sec = (115 - z["seconds"][k]).clip(0)
    focus = np.exp(-here / 700)
    inside = z["item"][row, c, 2]
    active = z["item"][row, c, 1]
    basic = np.c_[
        qty,
        qty == 1,
        qty[:, 0] - qty[:, 1],
        teams(x[:, 1, :, 5]),
        teams(x[:, 1, :, 7]),
        teams(gear[:, 1]),
        z["i"][k] < 5,
        sec,
        np.exp(-sec / 12),
        inside,
        active,
        inside & active,
        teams(focus),
        teams(np.exp(-other / 700)),
        focus[row, c],
        focus[row, g],
        expit((here[row, c] / 220 + 3.2 - sec) / 2),
        teams(aim[:, 1].max(2)),
        teams(aim[:, 1].max(1)),
    ]
    z["gate"] = z["seconds"][k] >= 90
    z["urgent"] = expit((12 + 3.2 + here[row, c] / 225 - sec) / 5)

    def roles(a, b, t, flags=None, radius=True):
        if flags is None:
            flags = z["signals"]
        now = x[:, t]
        ai = aim[:, t]
        vec = link[:, t]
        aside = live[:, :5] & (np.arange(5) != a[:, None])
        close = np.exp(-here[row, a] / 600)
        # Alternate Ts attract or return the nearest defender's aim.
        guarded = ai[row, b, :5] * aside
        challenge = ai[row, :5, b] * aside
        screen = link[row, t, b, :5, 0] * aside
        shared = [now[row, i, 5] for i in (a, b)]
        for j in (a, b):
            shared.extend(
                [
                    gear[row, t, j],
                    move[row, j],
                    ai[row, :, j].max(1),
                    ai[row, j].max(1),
                    ai[row, :, j].sum(1),
                    (vec[row, :, j, 0] * rivals[row, :, j]).max(1),
                ]
            )
        named = np.column_stack([*shared, ai[row, a, b], ai[row, b, a], vec[row, b, a, 0]])
        fight = np.c_[
            guarded.max(1),
            challenge.max(1),
            screen.max(1),
            guarded.sum(1),
            challenge.sum(1),
            close * guarded.max(1),
            (guarded * challenge).sum(1),
            ((screen > 0.3) & (focus[:, :5] < focus[row, a, None])).sum(1),
        ]
        init = x[row, 0, b, :3]
        shift = x[:, 0, :5, :3] - init[:, None]
        dist = np.linalg.norm(shift, axis=2)
        yaw = np.deg2rad(x[row, :, b, 3])
        bearing = np.arctan2(shift[:, :, 1], shift[:, :, 0])
        align = np.cos(yaw[:, :, None] - bearing[:, None])
        turn = (align[:, 1] - align[:, 0]).clip(-1, 1)
        sound = []
        for j, cut in enumerate((2000, 1100)):
            near = (dist <= (cut if radius else np.inf)) & flags[:, :5, j]
            competitor = near & aside
            sound.extend(
                [near[row, a], competitor.any(1), (competitor * turn).sum(1), (competitor * turn * screen).sum(1)]
            )
        return named, fight, np.column_stack(sound)

    named, fight, sound = roles(c, g, 1)
    peer = rotate(live)
    shifted = roles(peer[row, c], peer[row, g], 1)
    old = roles(c, g, 0)
    own = np.c_[z["signals"][row, g], z["older"][row, g], g == z["i"][k]]
    core = np.c_[basic, named, fight, own]
    rot = z["signals"][row[:, None], peer]
    z["audit"] = dict(
        plain=core,
        fire=np.c_[core, sound[:, :4]],
        foot=np.c_[core, sound[:, 4:]],
        cue=np.c_[core, sound],
        old=np.c_[core, roles(c, g, 1, z["older"])[2]],
        distant=np.c_[core, roles(c, g, 1, radius=False)[2]],
        static=np.c_[core, sound[:, [0, 1, 4, 5]]],
        rotate=np.c_[core, roles(c, g, 1, rot)[2]],
    )
    guard_start = x[row, 0, g, :3]
    guard_now = x[row, 1, g, :3]
    start = np.linalg.norm(x[:, 0, :5, :3] - guard_start[:, None], axis=2)
    now = np.linalg.norm(x[:, 1, :5, :3] - guard_now[:, None], axis=2)
    fast = np.linalg.norm(x[:, 1, :5, :2] - x[:, 0, :5, :2], axis=2).clip(0, 65) / 62.5
    near = (start <= 1100) & live[:, :5]
    kin = np.c_[
        core,
        near.sum(1),
        (near * fast).sum(1),
        (near & (fast > 0.55)).sum(1),
        near[row, c],
        fast[row, c],
        (fast * live[:, :5]).max(1),
        np.linalg.norm(guard_now - guard_start, axis=1).clip(0, 65) / 62.5,
        ((start - now).clip(-100, 100) * near).sum(1) / 100,
        (np.exp(-start / 500) * live[:, :5]).sum(1),
    ]
    z["audit"].update(move=kin, step=np.c_[kin, sound[:, 4:]], mismatch=np.c_[kin, roles(c, g, 1, rot)[2][:, 4:]])
    z["sound"] = sound

    return dict(
        shared=basic,
        named=np.c_[basic, named],
        silent=np.c_[basic, named, fight],
        full=np.c_[basic, named, fight, sound],
        wrong=np.column_stack([basic, *shifted]),
        earlier=np.column_stack([basic, *old]),
    )


STATE = np.indices((2, 2, 2)).reshape(3, 8).T.astype(float)


def outcomes(flags, counts):
    a, b, p = np.moveaxis(flags, -1, 0)
    return np.stack(
        np.broadcast_arrays(
            a,
            b,
            p,
            a * b,
            a * p,
            b * p,
            a * (counts[..., 0] == 1),
            b * (counts[..., 1] == 1),
            a * (counts[..., 0] <= 2),
            b * (counts[..., 1] <= 2),
            p * (counts[..., 0] - counts[..., 1]),
        ),
        axis=-1,
    )


def conditional(m, u, v, target, qty):
    # Chain rule with actual earlier labels during training only.
    coefs = []
    for t in range(3):
        x = m[u]
        if t:
            x = np.c_[x, target[u, :t]]
        w = fit(x, target[u, t], 100)
        coefs.append(w)

    def predict(matrix):
        law = np.ones((len(matrix), 8))
        for i, (t, w) in enumerate(zip(STATE.T, coefs, strict=True)):
            odds = (matrix @ w[: matrix.shape[1]])[:, None] + STATE[:, :i] @ w[matrix.shape[1] :]
            event = expit(odds)
            if i == 2:
                event *= ~np.any((qty[v, None, :] == 1) & (STATE[None, :, :2] == 1), axis=2)
            law *= np.where(t, event, 1 - event)
        np.testing.assert_allclose(law.sum(1), 1)
        return law

    return predict


def panel(z, s, raw):
    k = z["k"]
    d = z["d"]
    r = z["r"][k]
    y = d.win.to_numpy(float)[r]
    qty = z["qty"]
    with np.load(OUT / f"heathervalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["original"])
        base = f["combined"][z["use"]]
        access = f["access"][z["use"]]
    models = ["shared", "full", "named", "silent", "wrong", "earlier"]
    bank = {name: np.full((len(k), 4), np.nan) for name in models}
    direct = {name: np.full(len(k), np.nan) for name in ["shared", "full"]}
    target = z["outcome"]
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    seen = np.zeros(len(k))
    check = {key: np.full(len(k), np.nan) for key in z["audit"]}
    for tr, te in zip(train, test, strict=True):
        if s == "clean":
            ids = z["ids"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u = tr[r]
        v = te[r]
        if not v.any():
            continue
        seen[v] += 1
        for key, raw0 in z["audit"].items():
            h = intercept(design(raw0, u))
            check[key][v] = expit(h[v] @ fit(h[u], target[u, 1], 100))
        for name in ["shared", "named", "silent", "full"]:
            matrix = raw[name]
            m = intercept(design(matrix, u))
            if name == "shared":
                actual = outcomes(target[u], qty[u])
                hypothetical = outcomes(STATE[None], qty[v, None])
                w = fit(np.c_[m[u], actual], y[u], 60)
                cost = expit((m[v] @ w[: m.shape[1]])[:, None] + hypothetical @ w[m.shape[1] :])
                wipe = (qty[v, None, :] == 1) & (STATE[None, :, :2] == 1)
                cost = np.where(wipe[:, :, 0] != wipe[:, :, 1], wipe[:, :, 1], cost)
            if name in direct:
                direct[name][v] = expit(m[v] @ fit(m[u], y[u], 100))
            model = conditional(m, u, v, target, qty)

            def store(key, x, model=model, v=v, cost=cost):
                law = model(x)
                bank[key][v] = np.c_[(law * cost).sum(1), law @ STATE]

            store(name, m[v])
            if name == "full":
                mu = matrix[u].mean(0)
                sd = matrix[u].std(0).clip(0.05)
                for key in ["earlier", "wrong"]:
                    store(key, intercept(((raw[key][v] - mu) / sd).clip(-5, 5)))
    np.testing.assert_array_equal(seen, 1)
    assert all(np.isfinite(a).all() for a in bank.values())

    def apply(p):
        return np.clip(base + p, 0.001, 0.999)

    val = {key: apply(p[:, 0] - bank["shared"][:, 0]) for key, p in bank.items() if key != "shared"}
    val.update(
        combined=base,
        access=access,
        coarse=apply(direct["full"] - direct["shared"]),
        standalone=bank["full"][:, 0],
        half=(base + val["full"]) / 2,
    )
    val["gate"] = np.where(z["gate"], val["full"], base)
    val["urgent"] = base + z["urgent"] * (val["full"] - base)
    return val, bank, check


def main():
    z = setup()
    observations(z)
    raw = features(z)
    k = z["k"]
    r = z["r"][k]
    tick = z["tick"][k]
    frame = z["frame"].iloc[k].reset_index(drop=True)
    y = frame.win.to_numpy(float)
    scopes = dict(
        held=np.arange(len(k)),
        first=first(r, tick, -k),
        multiple=np.flatnonzero((z["qty"] >= 2).all(1)),
        close=np.flatnonzero(z["length"][np.arange(len(k)), 1, z["c"]].min(1) < 600),
        late=np.flatnonzero(z["seconds"][k] >= 90),
    )
    records = []
    for s in ["strict", "teams", "maps", "clean"]:
        val, bank, check = panel(z, s, raw)
        np.savez(
            OUT / f"irisvalue-{s}-local.npz",
            kills=z["kills"][k],
            carrier=z["c"],
            guard=z["g"],
            target=z["outcome"],
            guardtime=np.where(z["guardtime"] <= 8, z["guardtime"], -1),
            guard_step=check["step"],
            guard_move=check["move"],
            guard_cue=check["cue"],
            guard_plain=check["plain"],
            full_law=bank["full"],
            shared_law=bank["shared"],
            **val,
        )
        for q, task in enumerate(["win", "carrier", "guard", "plant"]):
            target = y if q == 0 else z["outcome"][:, q - 1]
            prob = val if q == 0 else {key: p[:, q] for key, p in bank.items()}
            ref = "combined" if q == 0 else "shared"
            for name, ix in scopes.items():
                if (s != "strict" or q) and name not in ["held", "first", "late"]:
                    continue
                pairs = [(ref, "full")]
                if name == "late" and q == 0:
                    pairs.extend([(a, "full") for a in ["named", "silent", "wrong", "earlier"]])
                if name == "held":
                    pairs += [(key, "full") for key in ["named", "silent", "wrong", "earlier"]]
                    if q == 0:
                        pairs += [
                            ("combined", "gate"),
                            ("combined", "urgent"),
                            ("coarse", "full"),
                            ("access", "full"),
                            ("combined", "half"),
                            ("combined", "standalone"),
                        ]
                n = len(records)
                evaluate(
                    records,
                    s,
                    "kill",
                    name,
                    frame.iloc[ix].reset_index(drop=True),
                    target[ix],
                    {key: p[ix] for key, p in prob.items()},
                    pairs,
                    np.ones(len(ix)),
                    task=task,
                )
                if name == "held":
                    row = records[n]
                    print(
                        s,
                        task,
                        len(ix),
                        *(round(row[a], 7) for a in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
        eligible = np.flatnonzero(check["cue"] >= 0.50)
        alarm = eligible[first(r[eligible], tick[eligible], check["cue"][eligible])]
        for name, ix in dict(held=scopes["held"], first=scopes["first"], alarm=alarm).items():
            tests = [("plain", "cue")]
            if name == "held":
                tests += [(a, "cue") for a in ["fire", "foot", "static", "rotate", "old", "distant"]]
            if name != "alarm":
                tests += [("move", "step"), ("mismatch", "step"), ("plain", "foot")]
            evaluate(
                records,
                s,
                "kill",
                name,
                frame.iloc[ix].reset_index(drop=True),
                z["outcome"][ix, 1],
                {key: p[ix] for key, p in check.items()},
                tests,
                np.ones(len(ix)),
                task="guard_audit",
            )
            if name == "alarm":
                hits = z["outcome"][ix, 1] > 0
                records[-1].update(hits=hits.sum(), lead=np.median(z["guardtime"][ix[hits]]))
        if s == "strict":
            for i in alarm[np.argsort(-(check["cue"][alarm] - check["plain"][alarm]))[:4]]:
                print(
                    "guard alarm",
                    z["kills"][k[i]],
                    frame["map"].iat[i],
                    frame["round"].iat[i],
                    z["c"][i],
                    z["g"][i],
                    z["sound"][i].round(2),
                    check["plain"][i],
                    check["cue"][i],
                    (z["guardtime"][i] if z["guardtime"][i] <= 8 else -1),
                    y[i],
                )
            for i in np.argsort(-abs(val["combined"] - val["full"]))[:5]:
                print(
                    "example",
                    z["kills"][k[i]],
                    frame["map"].iat[i],
                    frame["round"].iat[i],
                    z["c"][i],
                    z["g"][i],
                    z["outcome"][i],
                    y[i],
                    val["combined"][i],
                    val["full"][i],
                    bank["full"][i].round(3),
                    flush=True,
                )
    pd.DataFrame(records).to_csv(OUT / "irisvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
