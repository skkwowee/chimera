"""Matched lateral movement probes for named trades. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, rtcore_scene
from sight16 import clear as free
from worldrelayland16 import OUT, degrees, rays, read, rotate, run
from worldrelaywho16 import choose


def probes(d, pose, r, v, k, seconds, side, access, *, endpoints=None):
    def probe(slot):
        shifts = np.array([-40, 40, -80, 80])
        moved = np.repeat(pose[r], 4, axis=0)
        row = np.arange(len(moved)).reshape(-1, 4)
        moved[row, slot[:, None], :3] += side[:, None] * shifts[None, :, None]
        moved[:, :, 5] = 0
        for player in [v, k]:
            moved[row, player[:, None], 5] = 100
        frame = d.iloc[np.repeat(r, 4)].reset_index(drop=True)
        wall, smoke = rays(frame, moved, np.repeat(seconds[r], 4))
        ray = (row, v[:, None], k[:, None])
        line = wall[ray] & ~smoke[ray] & (pose[r, v, None, 14] < 0.1)
        ok = np.ones_like(line)
        for name, ind in d.iloc[r].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            start = np.repeat(pose[r[ind], slot[ind], :3], 4, axis=0)
            stop = moved[row[ind], slot[ind, None], :3].reshape(-1, 3)
            for height in [18, 46]:
                shift = [0, 0, height]
                ok[ind] &= free(scene, start + shift, stop + shift).reshape(-1, 4)
            ok[ind] &= ~free(scene, stop + [0, 0, 18], stop - [0, 0, 24]).reshape(-1, 4)
            del mesh, scene, tri

        if endpoints is not None and slot is v:
            endpoints.append((ok & line, moved[row, v[:, None], :3]))

        def bins(mask):
            return np.c_[mask[:, :2].any(1), mask[:, 2:].any(1)]

        return bins(ok), np.c_[bins(ok & line), bins(ok & ~line & access[:, None])]

    hf, hl = probe(v)
    kf, kl = probe(k)
    return hf, hl, kf, kl


def evaluate(clock, d, lead, i, pose, helpers, others, clear, death, trader, log, series, sample):
    if clock:
        return
    n = len(d)
    t = np.arange(n)
    r, v = np.where(helpers)
    k = i[r]
    z = read()
    src = d.source_row.to_numpy()
    ix = np.searchsorted(z["off"], 8 + lead, side="right") - 1
    h = z["off"][ix]
    np.testing.assert_array_equal(pose, z["x"][src, ix])
    prev = z["x"][src, ix - 1]
    velocity = (pose[:, :, :3] - prev[:, :, :3]) * 64 / (h - z["off"][ix - 1])[:, None, None]
    seconds = (z["tick"][src] + h - z["start"][src]) / 64
    toward = pose[r, k, :3] - pose[r, v, :3]
    dist = np.linalg.norm(toward, axis=1)
    side = toward[:, [1, 0, 2]] * [-1, 1, 0]
    side /= np.linalg.norm(side, axis=1, keepdims=True).clip(min=1)
    access = clear[r, v, k]

    hf, hl, kf, kl = probes(d, pose, r, v, k, seconds, side, access)
    events = np.zeros((n, 10, 2))
    for a, key in enumerate(d.key):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, actor, _, gun, kind, _ = log[lo:hi].T
        lag = tick - d.clock.iloc[a] - lead[a]
        for c, test in enumerate([(kind == 2) & (gun == 1), kind == 3]):
            sel = test & (lag <= 0) & (lag > -32) & (actor >= 0) & (actor < 10)
            np.maximum.at(events[a, :, c], actor[sel], np.exp(lag[sel] / 16))
    aim = np.exp(-degrees(pose) / 16)
    speed = np.linalg.norm(velocity, axis=2) / 250
    base = np.c_[
        np.exp(-dist / 600),
        access,
        aim[r, v, k],
        aim[r, k, v],
        access * aim[r, v, k],
        clear[r, k, v] * aim[r, k, v],
        pose[r, v, 5] / 100,
        pose[r, v, 7] / 5000,
        pose[r, k, 5] / 100,
        pose[r, v, 14] > 0.1,
        events[r, v],
        events[r, k],
        speed[r, v],
        speed[r, k],
        lead[r] / 64,
        helpers.sum(1)[r] / 4,
        hf,
        kf,
    ]
    pair = np.zeros((n, 10, 8))
    pair[r, v] = np.c_[hl, kl]
    swapped = pair[r, rotate(helpers)[r, v]]
    x = np.c_[base, hl, kl, swapped]
    design = np.zeros((n, 11, x.shape[1] + 1))
    design[r, v, :-1] = x
    design[:, 10, -1] = 4
    masks = np.zeros((5, design.shape[-1]))
    masks[:, : base.shape[1]] = 1
    masks[:, -1] = 1
    masks[1, -17:-13] = 1
    masks[2, -13:-9] = 1
    masks[3, -17:-9] = 1
    masks[4, -9:-1] = 1
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    names = d.pair.str.split("|", regex=False)
    live = np.c_[helpers, np.ones(n, bool)]
    y = np.c_[trader, ~trader.any(1)]
    assert y.sum() == n and live[y].all()
    rows = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        folds = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(series[tr], series[te]).any()
            folds.append((tr, te))
        pred = choose(design, live, np.ones(n, bool), y, wt, folds, masks)[:, :, :10]
        fixed = pred / pred.sum(2, keepdims=True) * pred[0].sum(1, keepdims=True)
        for scope, sel in [
            ("all", np.ones(n, bool)),
            ("blocked", ~(helpers & clear[t, :, i]).any(1)),
            ("multiple", helpers.sum(1) > 1),
        ]:
            weight = wt * sel

            def boot(x, weight=weight):
                return np.bincount(series, weights=x * weight)[sample].sum(1)

            for mode, probs in [("raw", pred), ("fixed", fixed)]:
                losses = ((probs - trader) ** 2).sum(2)
                for name, p, loss in zip(["base", "helper", "killer", "both", "swap"], probs, losses, strict=True):
                    diff = loss - losses[0]
                    lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                    prob = p.max(1)
                    rank = np.argsort(-prob)
                    rank = rank[sel[rank]]
                    first = np.unique(groups[rank], return_index=True)[1]
                    calls = rank[np.sort(first)[:100]]
                    hits = calls[trader[calls, p.argmax(1)[calls]]]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            mode=mode,
                            model=name,
                            n=sel.sum(),
                            events=trader[sel].sum(),
                            brier=np.average(loss, weights=weight),
                            delta=np.average(diff, weights=weight),
                            low=lo,
                            high=hi,
                            expected=prob[calls].sum(),
                            hits=len(hits),
                            median_ticks=np.median(death[hits, i[hits]]),
                        )
                    )
    out = pd.DataFrame(rows)
    print(out.query("scope=='all' and (mode=='raw' or split=='series')").to_string(index=False))
    out.to_csv(OUT / "worldrelaylane16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(evaluate)
