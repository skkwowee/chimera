"""Spectator-only first hit ablations for angular alignment under occlusion."""

import numpy as np
import pandas as pd
from worldrelayopentraderchoice16 import OUT, choice, sample
from worldrelayopentraderexposure16 import sight
from worldrelaypeekshotcontrol16 import degrees


def visibility():
    d, _, _, edge, first, other, lag, aim = sample()
    unique = first.any(1)
    truth = np.c_[first, ~unique]
    assert (truth.sum(1) == 1).all()

    meta, _, _, _, x, k, a, b, u, v, r, line, clear, check = sight()
    np.testing.assert_array_equal(meta.index, d.index)
    np.testing.assert_array_equal(aim, check)
    with np.load(OUT / "riebeckite_local/crocoitefeedray-sight-local.npz") as f:
        ix = pd.MultiIndex.from_arrays([f[c] for c in "rtpw"]).get_indexer(
            pd.MultiIndex.from_arrays([d.kill_row, d.kill_tick, k, d.fallen])
        )
        assert (ix >= 0).all()
        veil = f["veil"][ix, np.flatnonzero(f["hs"] == 32).item()][r, u, v]
    flash = x[r, u, 14] >= 0.1
    view = line[:, :, -1]
    assert not (veil & view).any()
    blocked = ~(veil | view)
    prior = line[:, :, :-1].any(2)
    groups = dict(clear=clear, flash=view & flash, smoke=veil, recent=blocked & prior, unseen=blocked & ~prior)
    assert (np.stack(list(groups.values())).sum(0) == 1).all()
    return d, edge, first, lag, aim, unique, truth, x, a, b, u, v, r, clear, flash, veil, blocked, prior, groups


def main():
    d, edge, first, lag, aim, unique, truth, x, a, b, u, v, r, clear, flash, veil, blocked, prior, groups = visibility()
    counts = []
    for key, mask in {**groups, "any_flash": flash}.items():
        hit = first & mask
        counts.append(
            dict(
                group=key,
                pairs=mask.sum(),
                hits=hit.sum(),
                within5=(mask & (aim >= np.exp(-0.5))).sum(),
                hits5=(hit & (aim >= np.exp(-0.5))).sum(),
                late_hits=hit[lag >= 16].sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderveil16_counts.csv", index=False)
    shuffled = x.copy()
    for team in [a[:, :, 0], b[:, 0, :]]:
        shuffled[r, team, 3:5] = x[r, np.roll(team, 1, axis=1), 3:5]
    wrong = np.exp(-degrees(shuffled)[r, u, v] / 10)
    # Replace only occluded angles. Keep the visible part and regularization identical.
    candidates = dict(full=aim, clear_only=aim * clear, swap=np.where(clear, aim, wrong))
    candidates.update({"drop_" + key: aim * ~mask for key, mask in groups.items() if key != "clear"})
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        z = edge["aligned"]
        flags = np.stack([flash, veil, blocked, prior], axis=2)
        z = np.dstack([z, flags, np.roll(flags, 20, axis=1)])

        for key, angle in candidates.items():
            p = choice(np.dstack([z, angle, np.roll(angle, 20, axis=1)]), first, masks)
            np.testing.assert_allclose(p.sum(1), 1)
            loss = -np.log(p[truth])
            if key == "full":
                ref = loss
            boot = np.bincount(s, loss - ref)[draws].sum(1) / np.bincount(s)[draws].sum(1)
            occ = -np.log(np.where(unique, 1 - p[:, -1], p[:, -1]))
            rows.append(
                dict(
                    split=name,
                    model=key,
                    logloss=loss.mean(),
                    delta=(loss - ref).mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    occurrence=occ.mean(),
                    identity=(loss - occ).sum() / unique.sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderveil16_scores.csv", index=False)


if __name__ == "__main__":
    main()
