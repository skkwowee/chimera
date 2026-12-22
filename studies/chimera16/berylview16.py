"""Beryl. Forecast the next teammate with a possible enemy on screen.

Primary. Yarrow development team pauses 32 ticks after a gun kill, unchanged
roster and >=2 living friends. Keep teams with no enemy on estimated screen
at the pause. Name the first single teammate with potential opponent sight
at eight-tick samples over the next 96 ticks (1.5s), else none. Include
ties as none, deaths and rounds ending early retain any prior credit.
Compare forward visibility probes against the same model without projection.
This is possible head or torso access under static geometry, estimated smoke,
scope, flash and reference FOV. It cannot establish perception, a physical
opening time or the absence of closer encounters between samples.

Inputs only through pause. Friendly movement and past possible screens,
anonymous step and gun reports under Xenotime distance and ally masking
conventions and static horizontal rays through +/-48 degrees. Look ahead a quarter
second by continuing the previous quarter-second displacement, with no
unseen positions or enemy identities. Test reversed motion, earlier
reports (older two bins duplicated), wrong listener and 90-degree rotated
quadrants. Friendly sharing assumed. Fan probes are pinned to world
positions ahead of current yaw at 250, 600 and 1200 units. Static rays
ignore smoke. Blocked translations get no open lines in the proxy.
Sight adds past on-screen flags, recent speed and static probes to body.
Motion adds forward probe changes, control adds reports to sight, full
combines them. Timing strips all angular terms. Rotate_step and rotate_gun
rotate just one channel. No hidden enemy positions enter predictor inputs.

Fresh requires no discharge from that player since pause and strictly
before first sight. Late requires a lag of >=64 ticks with no gunshot
or opposing firearm damage during ticks 1..63. Shoot requires a discharge
by the player starting at the screen sample through +64 ticks. Hit adds
gun HP from that shot time through the same horizon on any opponent first
visible in that sample. Survive adds no death through that horizon or
earlier round end. These events do not prove a response or a specific aim.

Direct models independently fit each event probability from mean and
maximum player features and its conditional identity allocation from
centered features. Ridge penalties 55 and 35. Clip and normalize shares.
Chain multiplies screen mass by conversion fitted on first observers in
training (ridge 45). Role isolates identity among realized first screens.
Strict excludes both teams, event and map. Teams permits common map. Maps
excludes map alone. Summed Brier includes none. Gains favor model vs ref.
Intervals resample series at fixed forecasts. First per round and side
scores top name above threshold. Gains there are observed minus predicted.
Quiet excludes friendly guns or possible gun reports in ticks 1..32.
Lead is median seconds to sample among hits. Pre counts those firing
before the sample. Printed slots one-based, 0 missing, 999 unavailable,
64 ticks/s. No causal inference. Multiple secondary contrasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT
from perception16 import frame
from recoverfield16 import rays
from rotateroute16 import bootstrap
from sapphireview16 import signals
from sight16 import TriangleMesh, clear, rtcore_scene
from varisciteview16 import ridge
from yarrowview16 import dataset
from zephyrview16 import eye


def sample(d, y):
    g = y["group"]
    use = np.bincount(g, y["visible"]) == 0
    h = np.flatnonzero(use)
    a = np.flatnonzero(use[g])
    r = y["r"][h]
    j = y["slots"][a]
    team = use.cumsum()[g[a]] - 1
    z = {k: y[k][h] for k in ("r", "tick", "side", "size", "win", "wait", "first")}
    z.update(slot=j, g=team, x=y["x"][a], peer=use[g].cumsum()[y["peer"][a]] - 1)
    assert np.all(team[z["peer"]] == team)
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as u:
            np.testing.assert_array_equal(f["ix"], u["ix"])
            parts.append((f["kills"][:, :2], f["x"][:, 3:], u["seconds"]))
    index = pd.MultiIndex.from_arrays(np.concatenate([item[0] for item in parts]).T)
    ok = ~index.duplicated(keep=False)
    ident = index[ok].get_indexer(pd.MultiIndex.from_arrays([r, z["tick"] - 32]))
    assert ident.min() >= 0
    ids, b, gather = np.unique(ident, return_index=True, return_inverse=True)
    bank = np.concatenate([item[1] for item in parts])[ok][ids]
    secs = np.concatenate([item[2] for item in parts])[ok][ids]
    actors = gather[team]
    np.testing.assert_allclose(z["x"][:, 4] * 90, secs[actors] + 0.5)
    z["past"] = bank[actors, :5, j]
    np.testing.assert_allclose(z["past"][:, 4, 5] / 100, z["x"][:, 5])
    cue = dict(r=r[b], tick=z["tick"][b], age=np.full(len(b), 32))
    signals(cue, np.load(OUT / "popfire-local.npz")["events"], np.concatenate([bank[:, :4], bank[:, :5]], axis=1))
    z["cue"] = cue["notes"][actors, j, :, :4]
    np.testing.assert_array_equal(z["cue"].any(-1).reshape(len(j), 8), z["x"][:, 33:41])
    # A separate screen query for history to exclude any future geometry.
    rivals = j[:, None] // 5 != np.arange(10)[None, :] // 5

    def view(offsets):
        buff = bank[:, offsets]
        valid = (buff[..., 5] > 0).any(2)
        key = np.where(valid)[0]
        x = buff[valid]
        clock = (secs[:, None] + offsets / 8)[valid]
        wall, smoke = rays(d.iloc[r[b[key]]].reset_index(drop=True), x, clock)
        potential = wall & ~smoke & frame(x, x[..., 10] > 0)[1] & (x[:, :, 14, None] <= 0)
        out = np.zeros((*valid.shape, 10, 10), bool)
        out[valid] = potential
        return out[actors, :, j] & rivals[:, None, :]

    previous = view(np.arange(5))
    assert not previous[:, 4].any()
    z["screens"] = previous[:, :4].any(2)
    print("pauses", len(r), "actors", len(j), "history", z["screens"].any(1).sum(), flush=True)
    future = view(np.arange(5, 17))
    seen = future.any(2)
    lag = np.where(seen.any(1), (seen.argmax(1) + 1) * 8, 999)
    first_lag = np.full(len(r), 999)
    np.minimum.at(first_lag, team, lag)
    tied = (lag == first_lag[team]) & (lag < 999)
    event = np.bincount(team, tied) == 1
    unique = tied & event[team]
    name = np.full(len(r), -1)
    name[team[unique]] = j[unique]
    hit_targets = future[np.arange(len(j)), seen.argmax(1)]
    expected = np.zeros((len(r), 10), bool)
    expected[team[unique]] = hit_targets[unique]
    z.update(lag=first_lag, name=name, event=event)
    print("screen", event.sum(), "tied", ((first_lag < 999) & ~event).sum(), flush=True)
    attach(z, expected)
    return z


def attach(z, expected):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    fire, hp, fall, pre = np.full((4, len(lo)), 999)
    for h in np.flatnonzero(z["event"]):
        _, tick, i, j, gun, kind, dmg = raw[lo[h] : hi[h]].T
        dt = tick - z["tick"][h]
        lag = z["lag"][h]
        window = (dt >= lag) & (dt <= lag + 64)
        a = z["name"][h]
        shot = (kind == 2) & (gun == 1) & (i == a)
        fire[h] = dt[shot & window].min(initial=999)
        pre[h] = dt[shot & (dt > 0) & (dt < lag)].min(initial=999)
        harm = (kind == 0) & (gun == 1) & (i == a) & (j >= 0) & (dmg > 0) & expected[h, j]
        hp[h] = dt[harm & window & (dt >= fire[h])].min(initial=999)
        fall[h] = dt[(kind == 1) & (j == a) & window].min(initial=999)
    z.update(fire=fire, hp=hp, fall=fall, pre=pre)
    event = z["event"]
    late = event & (z["lag"] >= 64) & z["wait"]
    fresh = event & (pre == 999)
    z["targets"] = dict(
        screen=event, fresh=fresh, late=late, shoot=fire < 999, hit=hp < 999, survive=(hp < 999) & (fall == 999)
    )
    print({k: int(v.sum()) for k, v in z["targets"].items()}, flush=True)


def visibility(d, z):
    # Fixed world probes span the horizontal view out to 1,200 units.
    # The same target samples are tested from translated origins.
    now = z["past"][:, 4]
    delta = now[:, :3] - z["past"][:, 2, :3]
    delta[:, 2] = 0
    eyes = eye(now)
    maps = d["map"].to_numpy()[z["r"]][z["g"]]
    result = np.zeros((3, len(now), 3, 9), bool)
    for name in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ix = np.flatnonzero(maps == name)
        yaw = np.deg2rad(now[ix, 3, None] + np.arange(-48, 49, 12))
        vectors = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
        target = eyes[ix, None, None, :] + vectors[:, None] * np.array([250, 600, 1200])[None, :, None, None]
        for k, sign in enumerate((0, 1, -1)):
            origin = eyes[ix] + sign * delta[ix]
            line = clear(scene, origin.repeat(27, axis=0), target.reshape(-1, 3)).reshape(-1, 3, 9)
            if sign:
                line &= clear(scene, eyes[ix], origin)[:, None, None]
            result[k, ix] = line
        del mesh, scene, tri

    def extent(x):
        return np.c_[x.mean(2), x[:, :, 3:6].mean(2), x[:, :, 0:3].mean((1, 2)), x[:, :, 6:].mean((1, 2))]

    fixed = result[0]

    def gain(new):
        return np.c_[extent(new & ~fixed), extent(fixed & ~new)]

    return extent(fixed), gain(result[1]), gain(result[2])


def inputs(d, z):
    static, ahead, back = visibility(d, z)
    x = z["x"]
    g = z["g"]
    eyes = z["past"]
    recent = eyes[:, 4, :2] - eyes[:, 2, :2]
    prior = eyes[:, 2, :2] - eyes[:, 0, :2]
    drift = np.c_[
        np.linalg.norm(prior, axis=1) / 60, np.linalg.norm(recent, axis=1) / 60, (recent * prior).sum(1) / 3600
    ]
    body = x[:, :33]
    view = np.c_[body, drift, z["screens"], static]

    def encode(c):
        flags = c.any(2).astype(float)
        # Restrict orientation encodings so quadrant rotation cannot just
        # relabel columns. Fit front sector and turn or movement matches.
        left = flags[:, :, 1] - flags[:, :, 3]
        front = flags[:, :, 0] - flags[:, :, 2]
        signed = x[:, 16:20].sum(1, keepdims=True)
        return np.c_[
            c.any(-1).reshape(len(g), 8),
            flags[:, :, 0],
            c[:, :, 0, 0],
            signed * left,
            front * x[:, 32, None] + left * x[:, 31, None],
            left * (static[:, 7] - static[:, 6])[:, None],
            front * static[:, 4, None],
        ]

    cues = z["cue"]
    early = np.repeat(cues[:, :, 2:], 2, axis=2)
    audio = encode(cues)
    rotate_step = cues.copy()
    rotate_gun = cues.copy()
    rotate_step[:, 0] = np.roll(cues[:, 0], 1, axis=-1)
    rotate_gun[:, 1] = np.roll(cues[:, 1], 1, axis=-1)
    full = np.c_[view, audio, ahead]
    loose = np.c_[view, ahead]
    quiet = ~(cues[:, 1].any((1, 2)) | x[:, 13].astype(bool))
    start = z["size"].cumsum() - z["size"]
    z["quiet"] = np.logical_and.reduceat(quiet, start)
    z["step"] = np.logical_or.reduceat(cues[:, 0].any((1, 2)), start)
    z["history"] = np.logical_or.reduceat(z["screens"].any(1), start)
    z["moving"] = np.logical_or.reduceat(np.linalg.norm(recent, axis=1) >= 30, start)
    print("quiet,step,moving", z["quiet"].sum(), z["step"].sum(), z["moving"].sum(), flush=True)
    return dict(
        body=body,
        sight=view,
        motion=loose,
        control=np.c_[view, audio],
        full=full,
        timing=np.c_[loose, audio[:, :8]],
        rotate_step=np.c_[loose, encode(rotate_step)],
        rotate_gun=np.c_[loose, encode(rotate_gun)],
        backward=np.c_[view, audio, back],
        wrong=np.c_[loose, encode(cues[z["peer"]])],
        rotate=np.c_[loose, encode(np.roll(cues, 1, axis=-1))],
        prior=np.c_[loose, encode(early)],
        step=np.c_[loose, encode(cues * np.array([1, 0], bool)[None, :, None, None])],
        gun=np.c_[loose, encode(cues * np.array([0, 1], bool)[None, :, None, None])],
    )


def forecast(d, z, forms):
    r, g, i, n = z["r"], z["g"], z["slot"], z["size"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for lst in folds.values():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
    start = n.cumsum() - n
    labels = np.column_stack(list(z["targets"].values())).astype(float)
    true = i == z["name"][g]
    assert np.array_equal(np.bincount(g, true), labels[:, 0])
    role = (true - 1 / n[g])[:, None]
    forecasts = {split: {} for split in folds}
    for name, x in forms.items():
        mean = np.add.reduceat(x, start, axis=0) / n[:, None]
        pooled = np.c_[mean, np.maximum.reduceat(x, start, axis=0)[:, 4:]]
        rates = ridge(pooled, labels, r >= 0, b, folds, 55, True)
        direct = {}
        for key, positive in z["targets"].items():
            direct[key] = ridge(x - mean[g], role, positive[g], b[g], folds, 35)
        conversion = ridge(np.c_[x, mean[:, 4:][g]], labels[g], true, b[g], folds, 45, True)
        for split in folds:
            answers = {}
            for idx, key in enumerate(z["targets"]):
                scores = (direct[key][split][:, 0] + 1 / n[g]).clip(0.005, 1)
                prob = scores / np.bincount(g, scores)[g]
                rate = rates[split][:, idx].clip(0.001, 0.999)
                answers[key] = prob * rate[g]
                if key == "screen":
                    answers["role"] = prob
                else:
                    answers["chain_" + key] = answers["screen"] * conversion[split][:, idx].clip(0.001, 0.999)
            forecasts[split][name] = answers
    return forecasts


def summarize(d, z, split, models, rows):
    r, g, slot = z["r"], z["g"], z["slot"]
    hit = z["name"][g] == slot
    event = z["event"]
    for task in models["full"]:
        key = task.removeprefix("chain_")
        target = event if key == "role" else z["targets"][key]
        true = hit & target[g]
        risks = event if key == "role" else r >= 0
        scopes = dict(all=risks)
        if task == "screen" and split == "strict":
            scopes.update(
                quiet=z["quiet"], quiet_step=z["quiet"] & z["step"], no_history=~z["history"], moving=z["moving"]
            )

        def loss(p, valid=true, any_event=target):
            return np.bincount(g, np.square(p - valid)) + np.square(np.bincount(g, p) - any_event)

        losses = {k: loss(pred[task]) for k, pred in models.items()}
        if task.startswith("chain_"):
            losses["direct"] = loss(models["full"][key])
        for scope, mask in scopes.items():
            ci = bootstrap(d, r[mask])
            for name, pred in models.items():
                if scope != "all" and name not in ("full", "motion", "control", "backward"):
                    continue
                if task.startswith("chain_") and name != "full":
                    continue
                ref = dict(
                    sight="body",
                    motion="sight",
                    control="sight",
                    full="control",
                    step="motion",
                    gun="motion",
                    body="full",
                ).get(name, "full")
                if task.startswith("chain_"):
                    ref = "direct"
                p = pred[task]
                rows.append(
                    dict(
                        split=split,
                        test="score",
                        task=task,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        hits=target[mask].sum(),
                        obs=target[mask].mean(),
                        pred=np.bincount(g, p)[mask].mean(),
                        loss=losses[name][mask].mean(),
                        **ci((losses[ref] - losses[name])[mask]),
                    )
                )
            if not task.startswith("chain_"):
                for ref in ("motion", "sight", "backward", "timing"):
                    rows.append(
                        dict(
                            split=split,
                            test="paired",
                            task=task,
                            scope=scope,
                            model="full",
                            ref=ref,
                            n=mask.sum(),
                            **ci((losses[ref] - losses["full"])[mask]),
                        )
                    )
    calls(d, z, split, models, rows)


def calls(d, z, split, models, rows):
    r, g, slot = z["r"], z["g"], z["slot"]
    team = r * 2 + z["side"]
    for task, cuts in dict(
        screen=[0.15, 0.25, 0.35, 0.45],
        late=[0.04, 0.08, 0.12],
        shoot=[0.15, 0.25],
        survive=[0.08, 0.15],
        chain_survive=[0.08, 0.15],
    ).items():
        key = task.removeprefix("chain_")
        target = z["targets"][key]
        for model in ["full", "control", "motion"]:
            if task != "screen" and model != "full":
                continue
            p = models[model][task]
            matrix = np.zeros((len(r), 10))
            matrix[g, slot] = p
            value = matrix.max(1)
            name = matrix.argmax(1)
            known = target & (name == z["name"])
            scopes = dict(all=r >= 0)
            if split == "strict" and model == "full":
                scopes.update(quiet=z["quiet"], quiet_step=z["quiet"] & z["step"])
            for scope, mask in scopes.items():
                for cut in cuts:
                    ids = first(team, z["tick"], value, mask & (value >= cut))
                    if len(ids) < 20:
                        continue
                    ok = known[ids]
                    good = ids[ok]
                    rows.append(
                        dict(
                            split=split,
                            test="first",
                            task=task,
                            scope=scope,
                            model=model,
                            n=len(ids),
                            cut=cut,
                            available=len(np.unique(team[mask])),
                            possible=len(np.unique(team[mask & target])),
                            hits=len(good),
                            miss=(~ok).sum(),
                            wrong=(target[ids] & ~ok).sum(),
                            pred=value[ids].mean(),
                            obs=ok.mean(),
                            lead=np.median(z["lag"][good]) / 64 if len(good) else None,
                            shot=z["targets"]["shoot"][good].sum(),
                            dealt=z["targets"]["hit"][good].sum(),
                            alive=z["targets"]["survive"][good].sum(),
                            late=z["targets"]["late"][good].sum(),
                            wins=z["win"][good].sum(),
                            pre=(z["pre"][good] < 999).sum(),
                            **bootstrap(d, r[ids])(ok - value[ids]),
                        )
                    )
                    if (split, task, model, scope, cut) == ("strict", "screen", "full", "all", 0.15):
                        long = good[z["targets"]["late"][good] & z["targets"]["survive"][good]]
                        for select in (long, ids[~ok]):
                            for j in select[np.argsort(-value[select])[:3]]:
                                meta = d.iloc[r[j]]
                                print(
                                    "example",
                                    meta["map"],
                                    meta["round"],
                                    r[j],
                                    z["tick"][j],
                                    value[j],
                                    name[j] + 1,
                                    z["name"][j] + 1,
                                    "quiet,step,seen",
                                    z["quiet"][j],
                                    z["step"][j],
                                    z["history"][j],
                                    "lag,first,fire,hit,death,win",
                                    z["lag"][j],
                                    z["first"][j],
                                    z["fire"][j],
                                    z["hp"][j],
                                    z["fall"][j],
                                    z["win"][j],
                                    flush=True,
                                )
    if split == "strict":
        for key, mask in z["targets"].items():
            rows.append(
                dict(
                    split=split,
                    test="outcome",
                    task=key,
                    n=mask.sum(),
                    wins=z["win"][mask].sum(),
                    obs=z["win"][mask].mean(),
                    pre=(z["pre"][mask] < 999).sum(),
                    lead=np.median(z["lag"][mask]) / 64,
                    shot=z["targets"]["shoot"][mask].sum(),
                    dealt=z["targets"]["hit"][mask].sum(),
                    alive=z["targets"]["survive"][mask].sum(),
                    late=z["targets"]["late"][mask].sum(),
                )
            )


if __name__ == "__main__":
    data, _, _, original = dataset()
    labels = sample(data, original)
    results = forecast(data, labels, inputs(data, labels))
    records = []
    for fold, out in results.items():
        summarize(data, labels, fold, out, records)
    pd.DataFrame(records).to_csv(OUT / "berylview.csv", index=False, float_format="%.8f")
