"""Separate helper and killer orientation updates on the latest pre-death geometry."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaypose16 import OUT, choose, degrees, fit, main, rays, read, updates


def controls(d, lead, m, i, eligible):
    z = read()
    r = np.flatnonzero(eligible)
    src = d.source_row.to_numpy()[r]
    index = np.searchsorted(z["off"], 8 + lead[r], side="right") - 1
    h = z["off"][index]
    assert (h <= 8 + lead[r]).all()
    now = z["x"][src, index]
    old = z["x"][src, np.searchsorted(z["off"], 8)]
    peers = rotate(m[r])
    t = np.arange(len(r))
    helpers = m[r]
    multi = helpers.sum(1) > 1
    assert (now[:, :, 5][helpers] > 0).all()
    assert (peers[helpers & multi[:, None]] != np.where(helpers & multi[:, None])[1]).all()
    wall, smoke = rays(d.iloc[r].reset_index(drop=True), now, (z["tick"][src] + h - z["start"][src]) / 64)
    clear = wall & ~smoke & (now[:, :, 14, None] < 0.1)
    access = clear[t, :, i[r]]
    distance = np.linalg.norm(now[:, :, :3] - now[t, i[r], None, :3], axis=2)
    angles = now[:, :, 3:5]
    initial = old[:, :, 3:5]
    change = angles - initial
    change[:, :, 0] = (change[:, :, 0] + 180) % 360 - 180
    copied = initial + change[t[:, None], peers]
    copied[:, :, 1] = np.clip(copied[:, :, 1], -89, 89)
    variants = {}
    for name in ["actual", "helper", "killer", "both", "swap"]:
        pose = now.copy()
        if name in ["helper", "both"]:
            pose[:, :, 3:5][helpers] = initial[helpers]
        if name in ["killer", "both"]:
            pose[t, i[r], 3:5] = initial[t, i[r]]
        if name == "swap":
            mask = helpers & multi[:, None] & (h[:, None] > 8)
            pose[:, :, 3:5][mask] = copied[mask]
        aim = np.exp(-degrees(pose) / 16)
        focus = aim[t, :, i[r]]
        reverse = clear[t, i[r], :] * aim[t, i[r], :]
        extra = np.zeros((len(d), 10, 5))
        extra[r] = np.stack([np.exp(-distance / 600), access, focus, access * focus, reverse], axis=2)
        variants[name] = extra
        np.testing.assert_array_equal(extra[r[h == 8]], variants["actual"][r[h == 8]])
    np.testing.assert_array_equal(variants["swap"][r[~multi]], variants["actual"][r[~multi]])
    print("multiple, refreshed, both", multi.sum(), (h > 8).sum(), (multi & (h > 8)).sum(), flush=True)
    return variants


def run():
    cache, scores, calls = [], [], []
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaypose16_scores.csv")

    def evaluate(split, d, state, lead, who, response, m, i, j, features, truth, wt, series, folds, risk, choice):
        if not cache:
            active, stats = updates(d, lead, m, i, j)
            cache.append((active, stats, controls(d, lead, m, i, active)))
        active, stats, variants = cache[0]
        groups = np.unique(d.key, return_inverse=True)[1]
        event = who >= 0
        base = np.c_[np.ones(len(d)), state, lead.clip(max=64) / 64, stats.max(1)]
        original = np.concatenate([features, stats], axis=2)
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        fit_masks = [(tr & active, te) for tr, te in folds]
        for name, extra in variants.items():
            design = np.c_[base, (extra * m[:, :, None]).max(1)]
            actors = np.concatenate([original, extra], axis=2)
            p = fit(design, event.astype(float), None, series, masks=fit_masks, sample_weight=wt)
            cond = choose(actors, m, event & active, truth, wt, fit_masks, np.ones((1, actors.shape[2])))[0]
            q = p[:, None] * cond
            if name == "actual":
                actual = p
                loss = ((q - truth) ** 2).sum(1)
                np.testing.assert_allclose(
                    np.average(loss, weights=wt * active),
                    prior.query("split==@split and model=='latest'").brier.iloc[0],
                    atol=1e-7,
                )
            for mode, forecast in [("full", q), ("choice", actual[:, None] * cond)]:
                ref = ((forecast - truth) ** 2).sum(1)
                for scope, mask in [("all", active), ("multiple", active & (m.sum(1) > 1))]:
                    w = wt * mask
                    den = np.bincount(series, weights=w)[sample].sum(1)
                    delta = np.bincount(series, weights=w * (loss - ref))
                    low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                    scores.append(
                        dict(
                            split=split,
                            scope=scope,
                            mode=mode,
                            control=name,
                            n=mask.sum(),
                            brier=np.average(loss, weights=w),
                            reference=np.average(ref, weights=w),
                            delta=delta.sum() / w.sum(),
                            low=low,
                            high=high,
                        )
                    )
            prob = q.max(1)
            actor = q.argmax(1)
            order = np.lexsort((-prob, d.clock.to_numpy() + lead))
            sel = order[active[order] & (prob[order] >= 0.3)]
            sel = sel[np.unique(groups[sel], return_index=True)[1]]
            hits = sel[actor[sel] == who[sel]]
            remaining = response[hits] - lead[hits]
            calls.append(
                dict(
                    split=split,
                    model=name,
                    alerts=len(sel),
                    correct=len(hits),
                    errors=len(sel) - len(hits),
                    expected=prob[sel].sum(),
                    median_seconds=np.median(remaining) / 64,
                    half_second=(remaining >= 32).sum(),
                )
            )
        print(split, scores[-4], flush=True)

    main(evaluate)
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelayview16_{k}.csv", index=False)


if __name__ == "__main__":
    run()
