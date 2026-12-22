"""Zeolite. Collective friendly activity and effective bursts.

Yarrow's development perspectives start 32 ticks after a gun kill with at
least two living teammates. The primary count is 0, 1 or 2+ players firing
from the first friendly shot through one second later. Any shot or opposing
gun damage before one second, or no friendly shot by five seconds, counts
as zero. First-call precision includes early events as misses. An effective
shooter deals opposing firearm damage and avoids dying for one second after
their first shot or until an earlier round end. This does not identify the
bullet responsible, a common target, deliberate help or an effect on wins.

Fit turn, firing, slowdown and damage counts directly, via individual
independence or via a shared quiet period. For burst, also factor into
waiting, firing and a second participant. Only the third stage varies in
the pair and role comparisons. Anonymous reports are proximity estimates,
not measured perception. Shared timing can come from distinct events.
Static geometry probes ignore dynamic obstructions. Never feed future
movement or realized shooter identities to forecasts.

Loss gain is reference minus model, with sums over classes for counts.
Calls and post-hoc win slices use observed minus predicted. Bootstrap
intervals resample series with predictions fixed. Multiple exploratory
comparisons, overlapping horizons and two side perspectives per event.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import norm
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from varisciteview16 import logistic, ridge, softmax
from yarrowview16 import dataset
from zephyrview16 import eye, gaze


def tracks(y):
    pieces = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            pieces.append((f["kills"][:, :2], f["x"][:, [3, 5, 7, 9, 11]]))
    key = pd.MultiIndex.from_arrays(np.concatenate([z[0] for z in pieces]).T)
    unique = ~key.duplicated(keep=False)
    selected = key[unique].get_indexer(pd.MultiIndex.from_arrays([y["r"], y["tick"] - 32]))
    assert selected.min() >= 0
    grid = np.concatenate([z[1] for z in pieces])[unique][selected]
    g, i = y["group"], y["slots"]
    x = grid[g, :, i]
    np.testing.assert_allclose(x[:, 2, 5] / 100, y["x"][:, 5])
    np.testing.assert_allclose(norm(x[:, 2, :2] - x[:, 0, :2]) / 115, y["x"][:, 30], atol=0.00001)
    return x


def targets(y, track):
    r, g, i = y["r"], y["group"], y["slots"]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    shot, burst, hit, alive = np.zeros((4, len(r), 10), bool)
    times = np.full((len(r), 10), 999)
    echo = np.full(len(r), 999)
    casualty = np.zeros(len(r), bool)
    for ix, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, u, v, gun, kind, dmg = raw[a:b].T
        dt = tick - y["tick"][ix]
        side = y["side"][ix]
        fire = (kind == 2) & (gun == 1) & (u >= 0) & (u // 5 == side) & (dt > 0)
        shot[ix, u[fire & (dt <= 32)]] = True
        onset = y["shoot"][ix]
        if not y["wait"][ix] or onset > 320:
            continue
        window = (dt >= onset) & (dt <= onset + 64)
        send = fire & window
        assert send.any() and np.min(dt[send]) == onset
        burst[ix, u[send]] = True
        np.minimum.at(times[ix], u[send], dt[send])
        echo[ix] = np.sort(times[ix])[1]
        oppose = (kind == 0) & (gun == 1) & (u >= 0) & (v >= 0) & (u // 5 != v // 5) & (dmg > 0)
        for actor in np.where(burst[ix])[0]:
            after = (dt >= times[ix, actor]) & (dt <= times[ix, actor] + 64)
            hit[ix, actor] = np.any(after & oppose & (u == actor))
            alive[ix, actor] = not np.any(after & (kind == 1) & (v == actor))
        casualty[ix] = np.any((dt > 0) & (dt <= onset + 128) & (kind == 1) & (v >= 0) & (v // 5 == side))
    assert burst.sum() == burst[g, i].sum()
    assert shot.sum() == shot[g, i].sum()
    assert np.array_equal(burst.any(1), y["wait"] & (y["shoot"] <= 320))
    pre = norm(track[:, 2, :2] - track[:, 1, :2])
    late = norm(track[:, 4, :2] - track[:, 3, :2])
    moving = pre >= 30
    brake = moving & y["valid"] & (track[:, 3, 5] > 0) & (late <= 12)
    y.update(eligible=np.bincount(g, moving), second=echo, casualty=casualty, fast=moving)
    labels = dict(
        burst=burst[g, i],
        fire=shot[g, i],
        turn=y["truth"] != 1,
        brake=brake,
        hit=hit[g, i],
        effective=(hit & alive)[g, i],
    )
    y["actors"] = labels
    y["outcomes"] = {k: np.minimum(2, np.bincount(g, z).astype(int)) for k, z in labels.items()}
    for k, count in y["outcomes"].items():
        print(k, np.bincount(count))
    print("wait", y["wait"].sum(), flush=True)


def inputs(d, y, history):
    # history has no frames beyond decision.
    assert history.shape[1] == 3
    g, n, start = y["group"], y["size"], y["start"]

    def mean(x):
        return np.add.reduceat(x, start, axis=0) / n[:, None]

    def pool(x):
        return np.c_[mean(x), np.maximum.reduceat(x, start, axis=0), np.minimum.reduceat(x, start, axis=0)]

    def counts(z):
        return np.add.reduceat(z.astype(int), start)

    x = y["x"]
    old, mid, now = history.transpose(1, 0, 2)
    pre = mid[:, :2] - old[:, :2]
    recent = now[:, :2] - mid[:, :2]
    heading = gaze(now)
    eyes = eye(now)
    speed = norm(recent)
    firing = x[:, 13] > 0
    # Xenotime timestamps 1..32. Channel order steps, gun.
    cues = x[:, 33:41].reshape(-1, 2, 4) > 0
    np.testing.assert_array_equal(x[:, -10:-8], y["sign"])
    y["silent"] = (counts(firing) == 0) & (counts(cues[:, 1].any(1)) == 0)
    y["hidden"] = counts(y["visible"]) == 0
    y["steps"] = counts(cues[:, 0].any(1)) > 0
    drift = np.c_[
        norm(pre) / 60,
        speed / 60,
        y["fast"],
        (recent * heading[:, :2]).sum(1) / 60,
        (recent * pre).sum(1) / 3600,
        (heading * gaze(mid)).sum(1),
    ]
    body = np.c_[x[:, :33], drift]
    solo = np.c_[x, drift]
    size = np.c_[np.ones(len(n)), np.eye(6)[n][:, 2:]]
    summary = np.c_[size, pool(solo)]
    self_info = np.c_[solo, mean(solo)[g]]
    a, k = np.where(np.arange(5) < n[g, None])
    b = start[g[a]] + k
    valid = b != a
    a, b = a[valid], b[valid]
    pair = g[a]
    ahead = eyes[b] - eyes[a]
    distance = norm(ahead)
    line = ahead / np.maximum(distance[:, None], 1)
    close = np.exp(-distance / 600)
    aim = (heading[a] * heading[b]).sum(1)
    toward = (heading[a] * line).sum(1)
    move = (recent[a] * recent[b]).sum(1) / 3600
    closing = (norm(old[b, :3] - old[a, :3]) - distance) / 200
    arm = (now[:, 8] > 0) & (now[:, 9] == 0) & (now[:, 14] <= 0)
    openings = eyes[a, None, :] + heading[a, None, :] * np.array([300, 750, 1300])[None, :, None]
    arena = d["map"].to_numpy()[y["r"]][pair]
    access = np.zeros((len(pair), 3), bool)
    for name in np.unique(arena):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ids = np.flatnonzero(arena == name)
        target = openings[ids].reshape(-1, 3)
        access[ids] = (
            clear(scene, eyes[a[ids]].repeat(3, axis=0), target) & clear(scene, eyes[b[ids]].repeat(3, axis=0), target)
        ).reshape(-1, 3)
        del mesh, scene, tri
    rays = openings - eyes[b, None, :]
    facing = (rays * heading[b, None, :]).sum(-1) / np.maximum(norm(rays), 1)
    aligned = (np.exp(7 * (facing - 1)) * access).max(1)
    basic = np.c_[
        close,
        close * toward,
        close * aim,
        move,
        close * move,
        close * closing,
        access.any(1),
        aligned,
        aligned * arm[b],
        aligned * arm[b] * arm[a],
    ]
    begin = np.r_[0, 1 + np.flatnonzero(np.diff(pair))]

    def aggregate(z):
        return np.c_[np.add.reduceat(z, begin, axis=0) / (n * (n - 1))[:, None], np.maximum.reduceat(z, begin, axis=0)]

    def sync(bins, shift=0):
        overlap = (bins[a] & np.roll(bins[b], shift, axis=-1)).any(2)
        shared = overlap[:, 0]
        shot = overlap[:, 1]
        return np.c_[
            shared * close,
            shot * close,
            aligned * shared,
            aligned * shot,
            close * shared * move,
            close * firing[a] * y["visible"][b],
            close * arm[a] * shared,
            aligned * y["visible"][a],
            close * y["fast"][a] * shared,
        ]

    paired = np.c_[summary, aggregate(basic)]
    forms = dict(
        rate=y["rate"],
        body=np.c_[size, pool(body)],
        pooled=summary,
        pair=paired,
        actual=np.c_[paired, aggregate(sync(cues))],
        wrong=np.c_[paired, aggregate(sync(cues[y["peer"]]))],
    )
    forms["shift"] = np.c_[paired, aggregate(sync(cues, 2))]
    y["sync"] = np.maximum.reduceat((cues[a, 0] & cues[b, 0]).any(1), begin)
    y["lane"] = np.maximum.reduceat(aligned, begin)
    y["inner"] = np.maximum.reduceat(np.c_[basic, sync(cues)], np.r_[0, 1 + np.flatnonzero(np.diff(a))], axis=0)
    y["body"] = np.c_[x[:, 1:14], x[:, 23:41], drift]
    y["base"] = np.c_[y["rate"], size[:, 1:], pool(drift)]
    return self_info, forms


def combine(p, start):
    q = p.clip(0, 0.9999999)
    zero = np.multiply.reduceat(1 - q, start, axis=0)
    one = zero * np.add.reduceat(q / (1 - q), start, axis=0)
    return np.stack([zero, one, 1 - zero - one], axis=-1)


def fit(d, y, self_info, forms):
    r, g, i, start = y["r"], y["group"], y["slots"], y["start"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    keys = list(y["actors"])
    actor = np.column_stack([y["actors"][k] for k in keys]).astype(float)
    counts = np.column_stack([y["outcomes"][k] for k in keys])
    flags = np.eye(3)[counts].reshape(len(r), -1)
    direct = {}
    for name, x in forms.items():
        direct[name] = ridge(x, flags, r >= 0, b, folds, 45, True)
    personal = ridge(self_info, actor, g >= 0, b[g], folds, 45, True)
    delayed = ridge(self_info, actor, y["wait"][g], b[g], folds, 45, True)
    ongoing = counts[:, 0] > 0
    responder = counts[:, 0] >= 2
    rate = y["base"]
    pooled = np.c_[rate, forms["pooled"][:, 5 : 5 + y["x"].shape[1]]]
    role = np.c_[np.ones(len(i)), y["body"]]
    shooters = i == y["actor"][g]
    variants = {"role": np.c_[role, y["inner"]], "pose": role}
    for split, lst in folds.items():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
        pred = {}
        for key, val in direct.items():
            p = val[split].reshape(len(r), len(keys), 3).clip(0.0001, 1)
            pred[key] = p / p.sum(-1, keepdims=True)
        for key, v in [("individual", personal[split]), ("delayed", delayed[split])]:
            z = v.clip(0, 1)
            z[~y["fast"], keys.index("brake")] = 0
            pred[key] = combine(z, start)
        # Shared hazards fitted on all eligible cases and training-only
        # delayed cases. Competing shooter identifies the likely active role.
        wait, any_event, win = np.zeros((3, len(r)))
        chance = {key: np.zeros(len(r)) for key in ["no_pair", "with_pair", "wrong_pair", "shift_pair", "role", "pose"]}
        compact = {
            key: np.c_[pooled, forms[key][:, forms["pooled"].shape[1] :]] for key in ["actual", "wrong", "shift"]
        }
        chances = {
            "no_pair": pooled,
            "with_pair": compact["actual"],
            "wrong_pair": compact["wrong"],
            "shift_pair": compact["shift"],
        }
        for train, test in lst:
            tr, te = train[b], test[b]
            wait[te] = logistic(rate, tr, y["wait"], te)
            any_event[te] = logistic(rate, tr & y["wait"], ongoing, te)
            win[te] = logistic(rate, tr, y["win"], te)
            for name, x in chances.items():
                chance[name][te] = logistic(x, tr & ongoing, responder, te)
            # In eight tied starts there is no unique first shooter.
            # They stay in held team evaluation and the event models.
            eligible = (tr & y["clean"])[g]
            for name, x in variants.items():
                z = x[te[g]]
                logits = z @ softmax(x, g, shooters, eligible)
                odds = np.exp(logits.clip(-20, 20))
                ids = g[te[g]]
                weights = odds / np.bincount(ids, odds)[ids]
                conditional = logistic(x, eligible & shooters, responder[g], te[g])
                chance[name][te] = np.bincount(ids, conditional * weights, minlength=len(r))[te]
        pred["delayed"] *= wait[:, None, None]
        pred["delayed"][:, :, 0] += 1 - wait[:, None]
        mass = wait * any_event
        staged = {key: np.c_[1 - mass, mass * (1 - q), mass * q] for key, q in chance.items()}
        print("fitted", split, flush=True)
        yield split, pred, staged, chance, win


def first_calls(d, y, split, models, rows):
    r, side = y["r"], y["side"]
    key = 2 * r + side
    count = y["outcomes"]["burst"]
    scopes = dict(all=r >= 0)
    if split == "strict":
        scopes.update(quiet=y["silent"] & y["hidden"], steps=y["silent"] & y["hidden"] & y["steps"])
    for name in ["pooled", "actual", "no_pair", "with_pair", "role"]:
        for scope, mask in scopes.items():
            if scope != "all" and name not in ("actual", "with_pair"):
                continue
            for minimum, cutoffs in [(1, [0.4, 0.5]), (2, [0.08, 0.12, 0.16])]:
                value = models[name][:, minimum:].sum(1)
                for cut in cutoffs:
                    ids = first(key, y["tick"], value, mask & (value >= cut))
                    if len(ids) < 15:
                        continue
                    ok = count[ids] >= minimum
                    hit = ids[ok]
                    lead = y["shoot"] if minimum == 1 else y["second"]
                    rows.append(
                        dict(
                            split=split,
                            test="call",
                            scope=scope,
                            task="burst",
                            model=name,
                            minimum=minimum,
                            cut=cut,
                            n=len(ids),
                            available=len(np.unique(key[mask])),
                            possible=len(np.unique(key[mask & (count >= minimum)])),
                            hits=len(hit),
                            false=len(ids) - len(hit),
                            early=(~y["wait"][ids]).sum(),
                            single=(count[ids] == 1).sum(),
                            pred=value[ids].mean(),
                            obs=ok.mean(),
                            lead=np.median(lead[hit]) / 64 if len(hit) else None,
                            global_lead=np.median(y["first"][hit]) / 64 if len(hit) else None,
                            won=y["win"][hit].sum(),
                            effective=(y["outcomes"]["effective"][hit] > 0).sum(),
                            two=(y["outcomes"]["effective"][hit] >= 2).sum(),
                            fall=y["casualty"][hit].sum(),
                            **bootstrap(d, r[ids])(ok - value[ids]),
                        )
                    )
                    if (split, scope, minimum, name, cut) == ("strict", "quiet", 2, "with_pair", 0.08):
                        for subset in (hit[y["outcomes"]["effective"][hit] > 0], ids[~ok]):
                            for j in subset[np.argsort(-value[subset])[:2]]:
                                m = d.iloc[r[j]]
                                use = y["group"] == j
                                print(
                                    "example",
                                    m["map"],
                                    m["round"],
                                    r[j],
                                    y["tick"][j],
                                    side[j],
                                    value[j],
                                    "reports",
                                    y["steps"][j],
                                    y["sync"][j],
                                    "times",
                                    y["first"][j],
                                    y["shoot"][j],
                                    y["second"][j],
                                    "shooters",
                                    y["slots"][use & y["actors"]["burst"]] + 1,
                                    "effective",
                                    y["slots"][use & y["actors"]["effective"]] + 1,
                                    "win",
                                    y["win"][j],
                                )


def evaluate(d, y, split, pred, staged, chance, win, rows):
    r = y["r"]
    scopes = dict(all=r >= 0)
    if split == "strict":
        scopes.update(quiet=y["hidden"] & y["silent"], sync=y["sync"], large=y["size"] >= 3, small=y["size"] == 2)
    ci = {k: bootstrap(d, r[mask]) for k, mask in scopes.items()}
    for col, (key, count) in enumerate(y["outcomes"].items()):
        models = {
            name: v[:, col].copy()
            for name, v in pred.items()
            if name != "delayed" or key in ("burst", "hit", "effective")
        }
        if key == "burst":
            models.update(staged)
            first_calls(d, y, split, models, rows)
        if key == "brake":
            for p in models.values():
                p[y["eligible"] < 2, 2] = 0
                p[y["eligible"] < 1, 1] = 0
                p /= p.sum(1, keepdims=True)
        truth = np.eye(3)[count]
        loss = {name: ((p - truth) ** 2).sum(1) for name, p in models.items()}
        for scope, mask in scopes.items():
            if scope != "all" and key not in ("burst", "fire", "effective"):
                continue
            for name, p in models.items():
                if scope != "all" and name not in ("actual", "with_pair", "pair", "role", "pooled"):
                    continue
                ref = dict(
                    pooled="body",
                    individual="pooled",
                    pair="pooled",
                    actual="pooled",
                    wrong="pair",
                    shift="pair",
                    delayed="individual",
                    no_pair="pooled",
                    with_pair="no_pair",
                    wrong_pair="with_pair",
                    shift_pair="with_pair",
                    role="pose",
                    pose="no_pair",
                ).get(name, "pooled")
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                rows.append(
                    dict(
                        split=split,
                        test="counts",
                        scope=scope,
                        task=key,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        obs=(count[mask] >= 2).mean(),
                        pred=p[mask, 2].mean(),
                        hits=(count[mask] >= 2).sum(),
                        single=(count[mask] == 1).sum(),
                        loss=loss[name][mask].mean(),
                        **ci[scope]((loss[ref] - loss[name])[mask]),
                    )
                )
            if scope != "all":
                continue
            for name, ref in [
                ("actual", "pair"),
                ("actual", "shift"),
                ("actual", "wrong"),
                ("actual", "individual"),
                ("with_pair", "actual"),
                ("with_pair", "role"),
                ("with_pair", "delayed"),
                ("role", "actual"),
            ]:
                if name not in models:
                    continue
                rows.append(
                    dict(
                        split=split,
                        test="paired",
                        scope=scope,
                        task=key,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        **ci[scope](loss[ref] - loss[name]),
                    )
                )
            if key == "burst":
                for name, ref in [
                    ("actual", "pooled"),
                    ("with_pair", "no_pair"),
                    ("with_pair", "actual"),
                    ("role", "with_pair"),
                    ("role", "pose"),
                ]:
                    binary = (models[name][:, 2] - (count >= 2)) ** 2
                    previous = (models[ref][:, 2] - (count >= 2)) ** 2
                    rows.append(
                        dict(
                            split=split,
                            test="multiple",
                            scope=scope,
                            task=key,
                            model=name,
                            ref=ref,
                            n=mask.sum(),
                            loss=binary.mean(),
                            **ci[scope](previous - binary),
                        )
                    )
    count = y["outcomes"]["burst"]
    action = count >= 1
    link = count >= 2
    subset = bootstrap(d, r[action])
    for name, q in chance.items():
        ref = (
            "no_pair"
            if name not in ("role", "wrong_pair", "shift_pair")
            else ("pose" if name == "role" else "with_pair")
        )
        z = (q - link) ** 2
        baseline = (chance[ref] - link) ** 2
        rows.append(
            dict(
                split=split,
                test="given",
                scope="all",
                task="burst",
                model=name,
                ref=ref,
                n=action.sum(),
                obs=link[action].mean(),
                pred=q[action].mean(),
                loss=z[action].mean(),
                **subset((baseline - z)[action]),
            )
        )
    if split != "strict":
        return
    effects = y["outcomes"]["effective"]
    for scope, mask in dict(
        solo=count == 1,
        group=count >= 2,
        zero=link & (effects == 0),
        one=link & (effects == 1),
        both=link & (effects == 2),
        early=link & (y["second"] <= y["shoot"] + 16),
        late=link & (y["second"] > y["shoot"] + 16),
    ).items():
        rows.append(
            dict(
                split=split,
                test="after",
                scope=scope,
                task="win",
                n=mask.sum(),
                obs=y["win"][mask].mean(),
                pred=win[mask].mean(),
                won=y["win"][mask].sum(),
                effective=(effects[mask] > 0).sum(),
                two=(effects[mask] == 2).sum(),
                fall=y["casualty"][mask].sum(),
                **bootstrap(d, r[mask])(y["win"][mask] - win[mask]),
            )
        )


if __name__ == "__main__":
    d, b, f, y = dataset()
    track = tracks(y)
    targets(y, track)
    self_info, forms = inputs(d, y, track[:, :3])
    rows = []
    for result in fit(d, y, self_info, forms):
        evaluate(d, y, *result, rows)
    pd.DataFrame(rows).to_csv(OUT / "zeoliteview.csv", index=False, float_format="%.8f")
