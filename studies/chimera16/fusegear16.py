"""Individual equipment forecasts before the round is settled.
Predict starting gear over 2,000, a tracked gun type present at both
observations, and ending the next buy with at least 4,000. Separate
outcomes only. Death, gun pickup, buying and trading can change gear.
"""

import numpy as np
import pandas as pd
from fusebehavior16 import features, multi
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts


def inputs():
    r, tick, age, live, player, base = features()
    with np.load(OUT / "fusebank-local.npz") as z:
        ix = z["ix"]
        np.testing.assert_array_equal((z["r"], z["tick"]), (r[ix], tick[ix]))
        score = z["score"]
        runs = z["streak"]
    with np.load(OUT / "fuseload-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        at = z["at"][ix]
    with np.load(OUT / "fusepulse-local.npz") as z:
        line = z["line"][ix, -1]
        route = z["route"][ix, -1]

    with np.load(OUT / "fusefield-local.npz") as z:
        j = np.searchsorted(z["r"], r[ix])
        initial = z["line"][j, -1]
        birth = z["x"][j, -1, :, 5]
    r, tick, age, live = r[ix], tick[ix], age[ix], live[ix]
    np.testing.assert_array_equal(at[:, :, 0] > 0, live)
    side = np.arange(10) // 5
    i = np.arange(len(r))[:, None]
    peer = rotate(live)

    def player_block(*args):
        return np.stack(args, axis=2)

    def join(*args):
        return np.concatenate(args, axis=2)

    def total(v):
        return v.reshape(-1, 2, 5).sum(2)

    def ratio(v):
        return total(v * live) / total(live)

    hp = at[:, :, 0] / 100
    cash = at[:, :, 1] / 5000
    gear = at[:, :, 2] / 5000
    guns = at[:, :, 3:] > 0
    ctx = player_block(
        np.broadcast_to(side, live.shape),
        np.broadcast_to(age[:, None], live.shape),
        hp,
        cash,
        gear,
        total(live)[:, side],
        total(live)[:, 1 - side],
        ratio(gear)[:, side],
        ratio(hp)[:, 1 - side],
        total(cash)[:, side],
        score[:, side],
        runs[:, 1 - side],
    )
    econ = join(ctx, guns.astype(float))
    place = join(econ, player["place"][ix, :, 12:], player_block(line / 1000, route / 1000))
    away = (line - initial).clip(-1500, 1500) / 1000
    exit_state = player_block(away, (away > 0.2), ratio(away)[:, side], ratio(away)[:, 1 - side])
    travel = join(player["motion"][ix, :, 21:], exit_state)
    old = join(player["stale"][ix, :, 21:], exit_state)
    move = join(place, travel)
    sight = player["sight"][ix, :, 26:]
    emissions = player["full"][ix, :, 33:]
    assert travel.shape[2] == 9 and sight.shape[2] == 7 and emissions.shape[2] == 7
    full = join(move, sight, emissions)
    models = dict(
        econ=econ,
        place=place,
        move=move,
        stale=join(place, old),
        swapped=join(place, travel[i, peer]),
        sight=join(move, sight),
        full=full,
        wrong=join(move, sight, emissions[i, peer]),
    )
    quiet = (birth == at[:, :, 0]).all(1)
    return r, tick, age, live, at, ix, models, {k: v[ix] for k, v in base.items()}, quiet, away


def labels(ix, r, tick, at):
    with np.load(OUT / "fuseload-labels-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"][ix], z["tick"][ix]))
        opening, buy = z["opening"][ix], z["buy"][ix]
    same = ((at[:, :, 3:] > 0) & (opening[:, :, 3:] > 0)).any(2)
    return np.stack([opening[:, :, 2] > 2000, same, buy[:, :, 2] >= 4000], axis=2)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, live, at, ix, models, _, clean, away = inputs()
    y = labels(ix, r, tick, at)
    i, j = np.where(live)
    target = y[i, j]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        saved = {}
        for a, b in sets(d, n, r, split):
            for key, z in models.items():
                if key not in saved:
                    saved[key] = np.full(y.shape, np.nan)
                train, test = a[i], b[i]
                assert np.isnan(saved[key][i[test], j[test]]).all()
                saved[key][i[test], j[test]] = multi(z[i[train], j[train]], target[train], z[i[test], j[test]])
        assert all(np.isfinite(v[use][live[use]]).all() for v in saved.values())
        np.savez_compressed(
            OUT / f"fusegear-{split}-local.npz",
            r=r[use],
            tick=tick[use],
            **{k: np.nan_to_num(v[use]) for k, v in saved.items()},
        )
        for h, task in enumerate(("opening", "same_type", "buy")):
            can = use[i]
            if h == 1:
                can = can & (at[i, j, 3:] > 0).any(1)
            for scope, part in dict(
                ct=j >= 5,
                t=j < 5,
                clean_ct=clean[i] & (j >= 5),
                away_ct=(j >= 5) & (away[i, j] > 0.2),
                early_ct=(j >= 5) & (age[i] <= 5),
            ).items():
                if task != "opening" and scope not in ("ct", "t"):
                    continue
                m = can & part
                truth = target[m, h]
                diff = setup(d, r[i[m]])
                prob = {k: v[i[m], j[m], h] for k, v in saved.items()}
                loss = {k: (v - truth) ** 2 for k, v in prob.items()}
                for k, v in prob.items():
                    row = dict(
                        split=split,
                        task=task,
                        scope=scope,
                        model=k,
                        n=m.sum(),
                        rounds=len(np.unique(r[i[m]])),
                        rate=truth.mean(),
                        forecast=v.mean(),
                        brier=loss[k].mean(),
                    )
                    for ref in ("econ", "place", "move", "stale", "swapped", "sight", "wrong"):
                        row.update({ref + "_" + f: g for f, g in diff(loss[ref] - loss[k]).items()})
                    rows.append(row)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusegear.csv", index=False)
    print(
        out.query("model=='full' and scope=='ct'")[
            [
                "split",
                "task",
                "n",
                "rate",
                "brier",
                "econ_gain",
                "place_gain",
                "move_gain",
                "swapped_gain",
                "swapped_low",
                "swapped_high",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
