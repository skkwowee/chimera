"""Separate the shooter's alignment, return aim and supporting angles. Development only."""

from functools import partial

import numpy as np
from worldfocusfire16 import audit, build, main, run, score


def extend(controls, models, x, u, v, live, kind, peer, ready, aim):
    n = len(x)
    row = np.arange(n)
    b = (kind == 0).argmax(1)
    s = (kind == 1).argmax(1)
    assert (live[row, b] & live[row, s]).all()

    def directed(src, dst):
        a = aim[row, src, dst]
        return np.c_[a[u] * (v == src[u]), a[u] * (v == dst[u])]

    shooter = directed(s, b)
    reverse = directed(b, s)

    def support(src, dst, helper, wrong=False):
        use = live & (kind == helper)
        target = peer[row, dst] if wrong else dst
        eligible = peer[row, dst] != dst
        mask = use & eligible[:, None]
        ix = row[:, None]
        access = ready[ix, np.arange(10), target[:, None]] & mask
        watch = aim[ix, np.arange(10), target[:, None]] * mask
        dist = np.linalg.norm(x[:, :, :3] - x[row, src, None, :3], axis=2)
        close = (np.exp(-dist / 600) * mask).max(1)
        # Credit either duelist with role-specific variables.
        pair = np.c_[access.any(1), watch.max(1)]
        return close, pair

    def make(wrong):
        left, a = support(s, b, 2, wrong)
        right, c = support(b, s, 3, wrong)
        links = np.c_[a, c]

        def assign(mat):
            return np.c_[mat[u] * (v == s[u])[:, None], mat[u] * (v == b[u])[:, None]]

        return assign(np.c_[left, right]), assign(links), links

    near, cover, links = make(False)
    _, swap, other = make(True)
    print(
        "both sides have helpers, responder support, killer support, changed",
        (near.sum(1) > 0).sum() // 2,
        links[:, 0].sum(),
        links[:, 2].sum(),
        (links != other).any(1).sum(),
        flush=True,
    )
    count = models["count"]
    duel = np.c_[count, shooter, reverse]
    close = np.c_[duel, near]
    mats = dict(
        count=count,
        pair=models["pair"],
        shooter=np.c_[count, shooter],
        reverse=np.c_[count, reverse],
        duel=duel,
        near=close,
        cover=np.c_[close, cover],
        wrong=np.c_[close, swap],
    )
    refs = dict(
        count="count",
        pair="count",
        shooter="count",
        reverse="count",
        duel="shooter",
        near="duel",
        cover="near",
        wrong="cover",
    )
    summary = np.zeros((n, 2 + near.shape[1] // 2 + cover.shape[1] // 2))
    np.maximum.at(summary, u, np.c_[shooter[:, 0], reverse[:, 0], near[:, :2], cover[:, :4]])
    designs = dict(matched=controls["matched"], expanded=np.c_[controls["matched"], 0.25 * summary])
    comparisons = [
        ("pair", "direct"),
        ("duel", "pair"),
        ("near", "duel"),
        ("cover", "near"),
        ("wrong", "cover"),
        ("cover", "direct"),
    ]
    return designs, mats, refs, comparisons, "worldduelcover16"


def evaluate(d, delay, age, *args):
    audit(d, delay, age, *args, configure=partial(build, age, extension=extend))


if __name__ == "__main__":
    main(extension=partial(run, audit=partial(score, audit=evaluate)), with_state=True)
