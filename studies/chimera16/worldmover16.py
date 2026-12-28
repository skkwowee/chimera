"""Freeze movers separately and test concurrent projected coverage. Development only."""

from functools import partial

import numpy as np
from worldshared16 import main, study


def movers(t, ix, k, q, ally, foe, bank, direct, ahead):
    e, i, j = t["e"], t["i"], t["j"]
    opener = t["k"][e]

    def group(slot):
        return np.where(slot == opener, 0, np.where(slot // 5 == opener // 5, 1, 2))

    def path(freeze=()):
        src, dst = np.isin(group(i), freeze), np.isin(group(j), freeze)
        fixed = src & dst
        mover = np.where(src, 1, np.where(dst, 0, 2))
        grid = np.zeros((*t["wall"].shape, 3), bool)
        grid[e, i, j] = t["options"][np.arange(len(e)), 0, :, mover]
        grid[e[fixed], i[fixed], j[fixed]] = t["wall"][e[fixed], i[fixed], j[fixed], None]
        mat = grid[ix]
        return np.stack(
            [
                mat[q[:, None], foe, k[:, None]],
                mat[q[:, None], k[:, None], foe],
                mat[q[:, None, None], ally[:, :, None], foe[:, None, :]].max(1),
                mat[q[:, None, None], foe[:, :, None], ally[:, None, :]].max(2),
            ],
            axis=2,
        )

    current = bank["current"]
    links = path()

    def features(mat):
        return np.c_[current, ahead(mat.any(3))]

    np.testing.assert_array_equal(features(links), bank["project"])
    variants = {"current": current, "project": bank["project"]}
    for g, name in enumerate(["opener", "ally", "enemy"]):
        frozen = path((g,))
        if g < 2:
            invariant = slice(2, 4) if g == 0 else slice(0, 2)
            np.testing.assert_array_equal(frozen[:, :, invariant], links[:, :, invariant])
        variants[name] = features(frozen)

    for mask, name in [(0, "static"), (1, "only_opener"), (2, "only_ally"), (4, "only_enemy")]:
        variants[name] = features(path(tuple(g for g in range(3) if not mask & (1 << g))))

    def repeat(mat):
        return np.tile(mat, (1, 4)).reshape(-1, 1)

    def common(shift):
        return (links[:, :, 0] & np.roll(links[:, :, 2], shift, axis=2)).any(2)

    together = common(0)
    marginal = ahead(links.any(3))[:, :-1]
    variants["marginal"] = np.c_[current, marginal]
    variants["sync"] = np.c_[current, marginal, repeat(together)]
    variants["shift"] = np.c_[current, marginal, repeat(common(1))]
    windows = [ahead(links[:, :, :, h]) for h in range(3)]
    variants["timed"] = np.c_[current, *windows]
    variants["early"] = np.c_[current, windows[0]]
    variants["late"] = np.c_[current, windows[-1]]
    tests = (
        [("project", key) for key in ["current", "opener", "ally", "enemy"]]
        + [("sync", key) for key in ["shift", "marginal", "project"]]
        + [("timed", key) for key in ["project", "early", "late"]]
    )
    summary = np.column_stack(
        [np.c_[links[:, :, :, h].sum(1), (links[:, :, 0, h] & links[:, :, 2, h]).sum(1)] for h in range(3)]
    )
    return (
        variants,
        tests,
        [("timed", "direct"), ("project", "direct"), ("timed", "motion")],
        np.c_[direct, summary],
        together.any(1),
    )


def attribution(scores):
    # Mask bits indicate moving opener, allies, then opponents. Single names denote the frozen group.
    names = ["static", "only_opener", "only_ally", "enemy", "only_enemy", "ally", "opener", "project"]
    tests = [("project", "static")]
    gains = []
    for bit, label in enumerate(["opener", "ally", "enemy"]):
        on, off = "with_" + label, "without_" + label
        masks = [i for i in range(8) if not i & (1 << bit)]
        weights = [1 / 3, 1 / 6, 1 / 6, 1 / 3]
        for key, flag in [(on, 1 << bit), (off, 0)]:
            scores[key] = sum(w * scores[names[i | flag]] for i, w in zip(masks, weights, strict=True))
        tests.append((on, off))
        gains.append(scores[on] - scores[off])
    np.testing.assert_allclose(sum(gains), scores["project"] - scores["static"], atol=1e-9)
    return tests


if __name__ == "__main__":
    main(partial(study, extension=movers, attribution=attribution, prefix="worldmover16"))
