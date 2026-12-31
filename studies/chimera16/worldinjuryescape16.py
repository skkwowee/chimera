"""Cover before firing after nonlethal damage. Development spectator analysis only."""

from pathlib import Path

import numpy as np
import pandas as pd
from recoverfield16 import TriangleMesh, clear, rtcore_scene
from worldinjurylink16 import OUT, data, fit, rotate


def blocked(d, shooter, body):
    # body has axes episode, scenario, pose fields.
    out = np.empty(body.shape[:2], bool)
    for name, ix in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        count = body.shape[1]
        start = np.repeat(shooter[ix, :3], count, axis=0)
        start[:, 2] += 64 - 18 * np.repeat(shooter[ix, 11], count)
        v = body[ix].reshape(-1, body.shape[-1])
        head = v[:, :3].copy()
        head[:, 2] += 64 - 18 * v[:, 11]
        torso = v[:, :3].copy()
        torso[:, 2] += 45 - 14 * v[:, 11]
        out[ix] = ~(clear(scene, start, head) | clear(scene, start, torso)).reshape(-1, count)
        del mesh, scene, tri
    return out


def evaluate(d, z, use, x, a, b, visible, helper, direct, win, cues, log, *, extension=None):
    valid = visible[np.arange(len(a)), a, b]
    d = d.loc[valid].reset_index(drop=True)
    x, a, b, helper, direct, win, cues = (v[valid] for v in (x, a, b, helper, direct, win, cues))
    ix = np.flatnonzero(use)[valid]
    n = len(ix)
    ids = np.arange(n)

    def pose(t):
        return z["x"][ix, np.flatnonzero(z["off"] == t).item()]

    initial = x[ids, b]
    shooter = x[ids, a]
    old = pose(-8)
    vel = x[:, :, :2] - old[:, :, :2]
    vel *= np.minimum(1, 35 / np.linalg.norm(vel, axis=2).clip(1))[:, :, None]
    vel[old[:, :, 5] <= 0] = 0
    own = vel[ids, b]
    peer = rotate(x[:, :, 5] > 0)[ids, b]
    alternate = vel[ids, peer]
    sideways = np.c_[-own[:, 1], own[:, 0]]
    paths = np.stack([own, -own, alternate, sideways, -sideways], axis=1)
    paths = paths[:, :, None] * np.array([1, 2, 3, 4])[None, None, :, None]
    projected = np.repeat(initial[:, None], 20, axis=1)
    projected[:, :, :2] += paths.reshape(n, 20, 2)
    probe = blocked(d, shooter, projected).reshape(n, 5, 4)
    frames = [pose(t) for t in [8, 16, 24, 32]]
    targets = np.stack([p[ids, b] for p in frames], axis=1)
    fixed = blocked(d, shooter, np.concatenate([initial[:, None], targets], axis=1))
    assert not fixed[:, 0].any()
    end = z["remaining"][ix]
    t = z["tick"][ix]
    stop = np.minimum(end, z["plant"][ix] - t)
    fire, hit, assist, death = np.full((4, n), 999)
    for q, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q]
        future = (dt > 0) & (dt <= 32)
        dealt = (kind == 0) & (hp > 0) & (gun == 1) & (v == a[q])
        for dest, mask in [
            (fire, (s == b[q]) & (kind == 2) & (gun == 1)),
            (hit, dealt & (s == b[q])),
            (assist, dealt & (s >= 0) & (s < 10) & (s != b[q]) & (s // 5 == b[q] // 5)),
            (death, (kind == 1) & ((v == a[q]) | (v == b[q]))),
        ]:
            ok = future & mask
            if ok.any():
                dest[q] = dt[ok].min()
    cover = np.full(n, 999)
    previous = np.zeros(n, bool)
    for h, p in enumerate(frames):
        at = 8 * (h + 1)
        live = (p[ids, a, 5] > 0) & (p[ids, b, 5] > 0) & (stop > at) & (death > at)
        observed = blocked(d, p[ids, a], targets[:, h : h + 1])[:, 0]
        hidden = live & observed & fixed[:, h + 1]
        cover[previous & hidden & (cover == 999)] = at
        previous = hidden
    limit = np.minimum(stop, death)
    escape = (cover < fire) & (cover < limit)
    fired = (fire <= cover) & (fire < limit)
    died = (death <= 32) & (death <= stop) & ~(escape | fired)
    ended = (stop <= 32) & ~(escape | fired | died)
    assert (escape.astype(int) + fired + died + ended <= 1).all()
    tasks = dict(
        cover=escape,
        fire=fired,
        return_hit=(hit <= 32) & (hit <= death) & (hit < stop),
        helper=(assist <= 32) & (assist <= death) & (assist < stop),
        death=died,
        winner=win,
    )
    print(
        "clear, stop, no response, ties",
        n,
        ended.sum(),
        (~(escape | fired | died | ended)).sum(),
        ((cover == fire) & (fire < limit)).sum(),
        flush=True,
    )
    print({name: label.sum() for name, label in tasks.items()}, flush=True)
    # Check the two damage labels independently against eligible log entries.
    for q, key in enumerate(z["r"][ix]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        events = log[lo:hi]
        tick = events[:, 1]
        horizon = min(t[q] + 32, t[q] + death[q], t[q] + stop[q] - 1)
        attackers = events[
            (tick > t[q])
            & (tick <= horizon)
            & (events[:, 3] == a[q])
            & (events[:, 4] == 1)
            & (events[:, 5] == 0)
            & (events[:, 6] > 0),
            2,
        ]
        assert tasks["return_hit"][q] == (b[q] in attackers)
        assert tasks["helper"][q] == any(0 <= i < 10 and i != b[q] and i // 5 == b[q] // 5 for i in attackers)
    speed = np.linalg.norm(own, axis=1) / 35
    base = np.c_[direct, cues[ids, b, 1:], cues[ids, a, 1:], speed, initial[:, 11], shooter[:, 11]]
    corner = np.c_[base, probe[:, 3:].reshape(n, -1)]
    bank = dict(
        base=base,
        corner=corner,
        motion=np.c_[corner, probe[:, 0]],
        reverse=np.c_[corner, probe[:, 1]],
        peer=np.c_[corner, probe[:, 2]],
    )
    if extension is not None:
        return extension(d, z, ix, x, a, b, t, stop, pose, bank, escape, cover, log)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    series = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    total = np.bincount(series, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, label in tasks.items():
            preds = {name: fit(m, label, None, series, masks=masks, sample_weight=wt) for name, m in bank.items()}
            pairs = [("corner", "base"), ("motion", "corner"), ("motion", "reverse"), ("motion", "peer")]
            if task == "winner":
                m = bank["motion"]
                preds["stack"] = np.full(n, np.nan)
                for tr, te in masks:
                    nested = [(tr, ~tr)] + [(tr & (series % 3 != h), tr & (series % 3 == h)) for h in range(3)]
                    aux = np.column_stack(
                        [
                            fit(m, v, None, series, masks=nested, sample_weight=wt)
                            for key, v in tasks.items()
                            if key != "winner"
                        ]
                    )
                    preds["stack"][te] = fit(np.c_[m, aux], win, None, series, masks=[(tr, te)], sample_weight=wt)[te]
                pairs.append(("stack", "motion"))
            for model, ref in pairs:
                loss = (preds[model] - label) ** 2
                other = (preds[ref] - label) ** 2
                diff = loss - other
                sums = np.bincount(series, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        ref=ref,
                        n=n,
                        rounds=rounds.max() + 1,
                        positive=label.sum(),
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldinjuryescape16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=evaluate)
