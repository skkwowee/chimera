"""Regular last-survivor pauses after a quiet half second. Development only."""

import numpy as np
import pandas as pd
from estuarygrid16 import OUT, development, flash, grid, read
from worldutilityid16 import degrees, rotate
from worldutilityid16 import fit as joint


def main(*, extension=None, all_sizes=False):
    z = read()
    meta = grid()
    np.testing.assert_array_equal(z["row"], meta["r"])
    np.testing.assert_array_equal(z["remaining"], meta["remaining"])
    live = z["live"]
    counts = live.reshape(-1, 2, 5).sum(2)
    keep = ((counts.min(1) >= 1) if all_sizes else (counts.min(1) == 1)) & ~z["damage"][:, 1].any((1, 2))
    d = development()[0].iloc[z["row"][keep]].reset_index(drop=True)
    live = live[keep]
    tick = z["tick"][keep]
    x = z["x"][keep, -1]
    remaining = z["remaining"][keep]
    assert (remaining > 0).all()
    n = len(d)
    u = np.arange(n)
    sight = (z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None])[keep]
    f = np.exp(-degrees(x) / 16)
    swap = x.copy()
    swap[:, :, 3:5] = x[u[:, None], rotate(live), 3:5]
    wrong = np.exp(-degrees(swap) / 16)
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 600)
    emit = z["emit"][keep, 1] > 0
    projected = z["line"][keep]
    options = []
    for side in [0, 1]:
        features = []
        for team in [side, 1 - side]:
            own = live & (np.arange(10) // 5 == team)
            opp = live & ~own
            pair = own[:, :, None] & opp[:, None, :]
            line = pair & sight

            def peak(v, pair=pair):
                return (v * pair).max((1, 2))

            count = own.sum(1)
            features.append(
                dict(
                    base=np.c_[
                        count / 5,
                        count == 1,
                        (x[:, :, 5] * own).sum(1) / 100,
                        (x[:, :, 7] * own).sum(1) / 5000,
                        peak(near),
                    ],
                    cues=np.c_[(emit[:, :, 0] & own).any(1), (emit[:, :, 1] & own).any(1), line.any((1, 2))],
                    aim=np.c_[peak(f), peak(f * line)],
                    swap=np.c_[peak(wrong), peak(wrong * line)],
                    motion=np.c_[peak(projected[:, 0] * f), peak(projected[:, 1] * f)],
                    reverse=np.c_[peak(projected[:, 2] * f), peak(projected[:, 3] * f)],
                )
            )

        def build(keys, features=features, side=side):
            return np.column_stack(
                [np.ones(n), np.full(n, side), d.seconds.to_numpy() / 115] + [v[k] for v in features for k in keys]
            )

        options.append(
            {
                name: build(keys.split())
                for name, keys in dict(
                    base="base",
                    line="base cues",
                    aim="base cues aim",
                    swap="base cues swap",
                    motion="base cues aim motion",
                    reverse="base cues aim reverse",
                ).items()
            }
        )
    design = {name: np.vstack([v[name] for v in options]) for name in options[0]}
    win = d.win.to_numpy().astype(int)
    np.testing.assert_array_equal(win, meta["win"][keep])
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = np.full(n, 999)
    with np.load(OUT / "popfire-local.npz") as archive:
        log = archive["events"]
    for q, key in enumerate(z["r"][keep]):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[q]
        hurt = (kind == 0) & (gun == 1) & (hp > 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        assert not (hurt & (dt > -32) & (dt <= 0)).any()
        first[q] = dt[hurt & (dt > 0) & (dt <= remaining[q])].min(initial=999)
    if extension is not None:
        return extension(z, meta, keep, d, design, live, rounds, first, log, sight, f, projected)
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    rows = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        blocks = [(tr * wt / wt[tr].mean(), te) for tr, te in masks]
        for horizon in [1, 2]:
            end = (remaining <= 64 * horizon) & (meta["delay"][keep] * 64 > remaining)
            y = np.where(end, 1 - win, 2)
            pred = {
                name: joint(v, np.tile(u, 2), np.repeat([0, 1], n), y, blocks, slots=2) for name, v in design.items()
            }
            pred["equal_clock"] = joint(design["motion"], np.tile(u, 2), np.repeat([0, 1], n), y, masks, slots=2)
            loss = {name: ((p - np.eye(3)[y]) ** 2).sum(1) for name, p in pred.items()}
            for model, ref in [
                ("equal_clock", "motion"),
                ("line", "base"),
                ("aim", "line"),
                ("aim", "swap"),
                ("motion", "aim"),
                ("motion", "reverse"),
                ("motion", "base"),
            ]:
                diff = loss[model] - loss[ref]
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        horizon=horizon,
                        n=n,
                        ends=end.sum(),
                        model=model,
                        ref=ref,
                        brier=wt @ loss[model] / wt.sum(),
                        reference=wt @ loss[ref] / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
            for name, p in pred.items():
                score = p[:, :2].max(1)
                for cut in [0.1, 0.2, 0.4, 0.6]:
                    eligible = np.flatnonzero(score >= cut)
                    order = eligible[np.lexsort((-score[eligible], tick[eligible], rounds[eligible]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    good = take[p[take, :2].argmax(1) == y[take]]
                    calls.append(
                        dict(
                            split=split,
                            horizon=horizon,
                            model=name,
                            cut=cut,
                            rounds=rounds.max() + 1,
                            positive_rounds=len(np.unique(rounds[end])),
                            calls=len(take),
                            correct=len(good),
                            with_hit=(first[good] < 999).sum(),
                            before_hit_half=((first[good] >= 32) & (first[good] < 999)).sum(),
                            false=len(take) - len(good),
                            expected=score[take].sum(),
                            lead_s=np.median(remaining[good]) / 64 if len(good) else None,
                            half=(remaining[good] >= 32).sum(),
                            second=(remaining[good] >= 64).sum(),
                        )
                    )
    for tag, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldsoloclock16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
