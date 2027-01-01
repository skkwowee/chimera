"""Forecast a newly open helper line from lateral routes sampled at death."""

from pathlib import Path

import numpy as np
import pandas as pd
from sight16 import TriangleMesh, rtcore_scene
from sight16 import clear as free
from worldpreaim16 import fit
from worldrelayland16 import OUT, degrees, rays, read, rotate, run


def main():
    cache = []

    def evaluate(clock, d, lead, i, pose, helpers, others, clear, death, trader, log, series, sample):
        t = np.arange(len(d))
        if clock == 0:
            cache.append((pose, helpers & ~clear[t, :, i]))
            return
        if clock != 32:
            return
        now, blocked = cache[0]
        r, v = np.where(blocked)
        k = i[r]
        opened = helpers[r, v] & clear[r, v, k]
        joint = opened & trader[r, v]
        assert opened.sum() == 198 and joint.sum() == 88
        z = read()
        src = d.source_row.to_numpy()
        ix = np.searchsorted(z["off"], 8 + lead, side="right") - 1
        h = z["off"][ix]
        np.testing.assert_array_equal(z["x"][src, ix], now)
        prev = z["x"][src, ix - 1]
        dt = (h - z["off"][ix - 1]) / 64
        velocity = (now[:, :, :3] - prev[:, :, :3]) / dt[:, None, None]
        toward = now[t, i, None, :3] - now[:, :, :3]
        dist = np.linalg.norm(toward, axis=2)
        side = toward[:, :, [1, 0, 2]] * [-1, 1, 0]
        side /= np.linalg.norm(side, axis=2, keepdims=True).clip(min=1)
        seconds = (z["tick"][src] + h - z["start"][src]) / 64
        # Slots can move in parallel here because static rays ignore player collisions.
        shifts = np.array([0, -40, 40, -80, 80])
        moved = np.repeat(now, len(shifts), axis=0)
        moved[:, :, :3] += (
            (blocked[None, :, :, None] * side[None] * shifts[:, None, None, None])
            .transpose(1, 0, 2, 3)
            .reshape(-1, 10, 3)
        )
        frame = d.iloc[np.repeat(t, len(shifts))].reset_index(drop=True)
        wall, smoke = rays(frame, moved, np.repeat(seconds, len(shifts)))
        row = r[:, None] * len(shifts) + np.arange(len(shifts))
        sight = wall[row, v[:, None], k[:, None]]
        fog = smoke[row, v[:, None], k[:, None]]
        assert not (sight[:, 0] & ~fog[:, 0] & (now[r, v, 14] < 0.1)).any()
        route = sight[:, 1:] & ~fog[:, 1:] & (now[r, v, None, 14] < 0.1)
        for name, ind in d.iloc[r].groupby("map").indices.items():
            tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            start = np.repeat(now[r[ind], v[ind], :3], 4, axis=0)
            stop = moved[row[ind, 1:], v[ind, None], :3].reshape(-1, 3)
            for height in [18, 46]:
                offset = [0, 0, height]
                route[ind] &= free(scene, start + offset, stop + offset).reshape(-1, 4)
            route[ind] &= ~free(scene, stop + [0, 0, 18], stop - [0, 0, 24]).reshape(-1, 4)
            del mesh, scene, tri
        events = np.zeros((len(t), 10, 2))
        for a, key in enumerate(d.key):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, tick, actor, _, gun, kind, _ = log[lo:hi].T
            lag = tick - d.clock.iloc[a] - lead[a]
            for c, test in enumerate([(kind == 2) & (gun == 1), kind == 3]):
                sel = test & (lag <= 0) & (lag > -32) & (actor >= 0) & (actor < 10)
                np.maximum.at(events[a, :, c], actor[sel], np.exp(lag[sel] / 16))
        aim = np.exp(-degrees(now) / 16)
        old = np.exp(-degrees(prev) / 16)
        focus = aim[r, v, k]
        baseline = np.c_[
            np.ones(len(r)),
            np.exp(-dist[r, v] / 600),
            focus,
            aim[r, k, v],
            now[r, v, 5] / 100,
            now[r, v, 7] / 5000,
            now[r, v, 14] > 0.09999,
            sight[:, 0],
            fog[:, 0],
            lead[r] / 64,
            blocked.sum(1)[r] / 4,
        ]
        vel = velocity[r, v]
        lateral = (vel * side[r, v]).sum(1) / 250
        motion = np.c_[
            baseline,
            np.linalg.norm(vel, axis=1) / 250,
            abs(lateral),
            (vel * toward[r, v]).sum(1) / dist[r, v].clip(min=1) / 250,
            np.linalg.norm(velocity[r, k], axis=1) / 250,
            old[r, v, k],
        ]
        cues = np.c_[events[r, v], events[r, k]]
        static = np.c_[motion, cues, route[:, :2].any(1), route[:, 2:].any(1)]

        def align(speed):
            aligned = route * np.maximum(speed[:, None] * np.sign(shifts[1:]), 0)
            return np.c_[static, aligned[:, :2].max(1), aligned[:, 2:].max(1), aligned.max(1) * focus]

        swapped = velocity[r, rotate(blocked)[r, v]]
        designs = dict(
            base=baseline,
            motion=motion,
            cues=np.c_[motion, cues],
            routes=static,
            aligned=align(lateral),
            reverse=align(-lateral),
            swap=align((swapped * side[r, v]).sum(1) / 250),
        )
        groups = np.unique(d.key.to_numpy()[r], return_inverse=True)[1]
        wt = 1 / np.bincount(groups)[groups]
        names = d.pair.iloc[r].str.split("|", regex=False)
        s = series[r]

        def boot(x):
            return np.bincount(s, weights=x * wt, minlength=sample.shape[1])[sample].sum(1)

        rows = []
        delay = z["off"][np.searchsorted(z["off"], 8 + lead + 32, side="right") - 1] - 8 - lead
        print(
            "n,exits,opening sample ticks",
            len(r),
            sum(~helpers[r, v]),
            np.quantile(delay[r[opened]], [0, 0.5, 1]),
            flush=True,
        )
        for split, fold in [
            ("series", s % 5),
            ("maps", np.unique(d["map"].to_numpy()[r], return_inverse=True)[1]),
            ("teams", np.unique(d.pair.to_numpy()[r], return_inverse=True)[1]),
        ]:
            folds = []
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "teams":
                    tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
                folds.append((tr, te))
            for task, target in [("open", opened), ("joint", joint)]:
                probs = {
                    name: fit(x, target.astype(float), None, s, masks=folds, sample_weight=wt)
                    for name, x in designs.items()
                }
                for name, p in probs.items():
                    loss = (p - target) ** 2
                    diff = loss - (probs["aligned"] - target) ** 2
                    lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                    rank = np.argsort(-p)
                    first = np.unique(groups[rank], return_index=True)[1]
                    calls = rank[np.sort(first)[:100]]
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            model=name,
                            n=len(r),
                            events=target.sum(),
                            brier=np.average(loss, weights=wt),
                            minus_aligned=np.average(diff, weights=wt),
                            low=lo,
                            high=hi,
                            expected=p[calls].sum(),
                            hits=target[calls].sum(),
                        )
                    )
            print(split, flush=True)
        out = pd.DataFrame(rows)
        print(out.query("split=='series' or model in ['cues','aligned','routes']").to_string(index=False))
        out.to_csv(OUT / "worldrelaypeek16_scores.csv", index=False, float_format="%.8f")

    run(evaluate)


if __name__ == "__main__":
    main()
