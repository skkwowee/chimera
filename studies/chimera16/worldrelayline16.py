"""Which currently screened helper gains access 250 ms later? Development only."""

import numpy as np
import pandas as pd
from gapcorner16 import paths
from worldrelayhit16 import OUT, degrees, fit, observations, rays, read


def edges(d, now, past, helpers, threat, line, cover):
    e, a, b, grid = paths(d, now, past)
    sel = helpers[e, a] & (b == threat[e]) & ~line[e, a]
    r, i, j = e[sel], a[sel], b[sel]
    angles = degrees(now)
    aim = np.exp(-angles[r, i, j] / 16)
    dist = np.linalg.norm(now[r, i, :3] - now[r, j, :3], axis=1)
    speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2) / 64
    base = np.c_[
        cover[r], aim, np.exp(-angles[r, j, i] / 16), np.exp(-dist / 600), speed[r, i], speed[r, j], now[r, i, 14] > 0.1
    ]

    def extra(g):
        return np.c_[base, g, g * aim]

    fwd, rev, peer, left, right = grid[sel, :, 0, :].transpose(1, 0, 2)
    opts = dict(
        base=base,
        both=extra(fwd[:, 2]),
        helper=extra(fwd[:, 0]),
        opponent=extra(fwd[:, 1]),
        reverse=extra(rev[:, 2]),
        peer=extra(peer[:, 2]),
        lateral=extra(left[:, 2] | right[:, 2]),
    )
    frame = d.iloc[r].copy()
    frame["helper"] = i
    frame["target"] = j
    return frame, opts


def main(evaluate=None):
    parts = [observations(race=True, reverse=v, project=edges)[1] for v in (False, True)]
    d = pd.concat([f for f, _ in parts], ignore_index=True)
    opts = {k: np.vstack([x[k] for _, x in parts]) for k in parts[0][1]}
    z = read()
    source, idx = np.unique(d.source_row, return_inverse=True)
    rows = np.unique(d.source_row, return_index=True)[1]
    np.testing.assert_array_equal(z["r"][source], d.key.to_numpy()[rows])
    np.testing.assert_array_equal(z["tick"][source], d.stamp.to_numpy()[rows])
    future = z["x"][source][:, z["off"] == 48][:, 0]
    clock = (z["tick"][source] + 48 - z["start"][source]) / 64
    vis, smoke = rays(d.iloc[rows].reset_index(drop=True), future, clock)
    i, j = d.helper.to_numpy(), d.target.to_numpy()
    # Death is inclusive for hits, but an opening must strictly precede it.
    safe = (d.exit_tick.to_numpy() > 16) & (d.help_tick.to_numpy() > 16) & (d.counter_tick.to_numpy() > 16)
    live = future[:, :, 5] > 0
    safe &= (
        live[idx, i]
        & live[idx, j]
        & (live.sum(1)[idx] == (z["x"][source][:, z["off"] == 32][:, 0, :, 5] > 0).sum(1)[idx])
    )
    clear = safe & vis[idx, i, j] & ~smoke[idx, i, j] & (future[idx, i, 14] < 0.1)
    aligned = clear & (degrees(future)[idx, i, j] <= 10)
    print(len(d), safe.sum(), clear.sum(), aligned.sum(), flush=True)
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    scores, calls, replay = [], [], []
    selections = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, y in [("clear", clear), ("aligned", aligned)]:
            pred = {k: fit(x, y.astype(float), None, series, masks=masks, sample_weight=wt) for k, x in opts.items()}
            loss = (pred["both"] - y) ** 2

            # Offline ranking over completed rounds. One highest-scoring edge per round.
            def rank(prob, groups=groups):
                order = np.argsort(-prob, kind="stable")
                best = order[np.sort(np.unique(groups[order], return_index=True)[1])][:50]
                assert len(np.unique(groups[best])) == 50
                return best

            for name, prob in pred.items():
                assert np.isfinite(prob).all()
                ref = (prob - y) ** 2
                delta = np.bincount(series, weights=wt * (loss - ref))
                low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                meta = dict(split=split, task=task, model=name, n=len(y), positive=y.sum())
                best = rank(prob)
                if evaluate is not None:
                    selections.append((meta, best, prob[best].sum()))
                replay.append(
                    dict(
                        **meta,
                        budget=len(best),
                        hits=y[best].sum(),
                        expected=prob[best].sum(),
                        rounds=len(np.unique(groups[y])),
                    )
                )
                scores.append(
                    dict(
                        **meta,
                        brier=np.average(ref, weights=wt),
                        both_minus_model=np.average(loss - ref, weights=wt),
                        low=low,
                        high=high,
                    )
                )
                order = np.lexsort((-prob, d.stamp.to_numpy()))
                for cutoff in (0.1, 0.2):
                    sel = order[prob[order] >= cutoff]
                    sel = sel[np.unique(groups[sel], return_index=True)[1]]
                    hits = sel[y[sel]]
                    calls.append(
                        dict(
                            **meta,
                            cutoff=cutoff,
                            alerts=len(sel),
                            correct=len(hits),
                            errors=len(sel) - len(hits),
                            expected=prob[sel].sum(),
                            positive_rounds=len(np.unique(groups[y])),
                        )
                    )
    if evaluate is not None:
        return evaluate(d, clear, aligned, selections)
    for k, rows in [("scores", scores), ("calls", calls), ("replay", replay)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelayline16_{k}.csv", index=False)


if __name__ == "__main__":
    main()
