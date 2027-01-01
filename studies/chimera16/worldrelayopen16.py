"""Reconstruct how sampled helper-to-killer firing lines open. Development only."""

import numpy as np
import pandas as pd
from worldrelayland16 import OUT, degrees, rays, read, rotate, run
from worldrelaywho16 import choose


def main():
    cache, counts, rows = [], [], []

    def evaluate(clock, d, lead, i, pose, helpers, others, clear, death, trader, log, series, sample):
        t = np.arange(len(d))
        if not clock:
            cache.append((pose, helpers & clear[t, :, i]))
            return
        old, initial = cache[0]
        r = np.flatnonzero(helpers.any(1))
        n = len(r)
        m = helpers[r]
        now = pose[r]
        killer = i[r]
        a = np.arange(n)
        z = read()
        src = d.source_row.to_numpy()[r]
        ix = np.searchsorted(z["off"], 8 + lead[r] + clock, side="right") - 1
        h = z["off"][ix]
        np.testing.assert_array_equal(now, z["x"][src, ix])
        seconds = (z["tick"][src] + h - z["start"][src]) / 64
        frame = d.iloc[r].reset_index(drop=True)

        def line(freeze):
            p = now.copy()
            for col in [0, 1, 2, 11]:
                p[:, :, col][freeze] = old[r, :, col][freeze]
            wall, smoke = rays(frame, p, seconds)
            return wall[a, :, killer] & ~smoke[a, :, killer] & (now[:, :, 14] < 0.1) & m

        shooter = np.arange(10) == killer[:, None]
        neither = line(m | shooter)
        helper = line(shooter)
        enemy = line(m)
        both = clear[r, :, killer] & m
        truth = trader[r] & m
        assert truth.sum() == {32: 547, 64: 379}[clock]
        opened = both & ~initial[r]
        categories = {
            "already": both & initial[r],
            "utility": opened & neither,
            "helper": opened & ~neither & helper & ~enemy,
            "killer": opened & ~neither & ~helper & enemy,
            "either": opened & ~neither & helper & enemy,
            "joint": opened & ~neither & ~helper & ~enemy,
            "blocked": m & ~both,
        }
        np.testing.assert_array_equal(sum(categories.values()), m)
        remaining = death[r, killer] - clock
        for name, sel in categories.items():
            hits = sel & truth
            counts.append(
                dict(
                    clock=clock,
                    category=name,
                    pairs=sel.sum(),
                    returns=hits.sum(),
                    median_ticks=np.median(remaining[hits.any(1)]) if hits.any() else np.nan,
                )
            )
        aim = np.exp(-degrees(now) / 16)
        distance = np.linalg.norm(now[:, :, :3] - now[a, killer, None, :3], axis=-1)
        move = np.linalg.norm(now[:, :, :3] - old[r, :, :3], axis=-1)
        base = [
            np.exp(-distance / 600),
            aim[a, :, killer],
            aim[a, killer, :],
            initial[r],
            now[:, :, 5] / 100,
            now[:, :, 7] / 5000,
            move / 120,
            np.broadcast_to(move[a, killer, None] / 120, m.shape),
            np.broadcast_to(m.sum(1)[:, None] / 4, m.shape),
        ]
        extra = np.stack([neither, helper, enemy, both, both * aim[a, :, killer]], axis=-1)
        wrong = extra[a[:, None], rotate(m)]
        x = np.concatenate([np.stack(base, axis=-1), extra, wrong], axis=-1)
        design = np.zeros((n, 11, x.shape[-1] + 1))
        design[:, :10, :-1] = x
        design[:, 10, -1] = 4
        y = np.c_[truth, ~truth.any(1)]
        live = np.c_[m, np.ones(n, bool)]
        assert y.sum() == n and live[y].all()
        models = {
            "base": [],
            "neither": [0],
            "helper": [0, 1],
            "killer": [0, 2],
            "current": [3, 4],
            "history": [0, 1, 2, 3, 4],
            "swap": [5, 6, 7, 8, 9],
        }
        masks = np.ones((len(models), design.shape[-1]))
        masks[:, len(base) : -1] = 0
        for l, cols in enumerate(models.values()):
            for col in cols:
                masks[l, len(base) + col] = 1
        groups = np.unique(frame.key, return_inverse=True)[1]
        wt = 1 / np.bincount(groups)[groups]
        s = series[r]
        names = frame.pair.str.split("|", regex=False)

        def boot(v):
            return np.bincount(s, weights=wt * v, minlength=sample.shape[1])[sample].sum(1)

        for split, fold in [
            ("series", s % 5),
            ("maps", np.unique(frame["map"], return_inverse=True)[1]),
            ("teams", np.unique(frame.pair, return_inverse=True)[1]),
        ]:
            folds = []
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "teams":
                    tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
                assert tr.any() and not np.isin(s[tr], s[te]).any()
                folds.append((tr, te))
            pred = choose(design, live, np.ones(n, bool), y, wt, folds, masks)
            losses = ((pred[:, :, :10] - truth) ** 2).sum(2)
            for name, p, loss in zip(models, pred, losses, strict=True):
                diff = loss - losses[4]
                lo, hi = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
                best = p[:, :10].argmax(1)
                prob = p[a, best]
                calls = prob >= 0.3
                hits = calls & truth[a, best]
                rows.append(
                    dict(
                        clock=clock,
                        split=split,
                        model=name,
                        n=n,
                        events=truth.sum(),
                        brier=np.average(loss, weights=wt),
                        minus_current=np.average(diff, weights=wt),
                        low=lo,
                        high=hi,
                        calls=calls.sum(),
                        expected=prob[calls].sum(),
                        hits=hits.sum(),
                        lead=np.median(remaining[hits]),
                    )
                )

    run(evaluate)
    for suffix, out in [("counts", pd.DataFrame(counts)), ("scores", pd.DataFrame(rows))]:
        print(
            (out if suffix == "counts" else out.query("split=='series' or model in ['current','history']")).to_string(
                index=False
            )
        )
        out.to_csv(OUT / f"worldrelayopen16_{suffix}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
