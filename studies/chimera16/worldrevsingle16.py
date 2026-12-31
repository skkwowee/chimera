"""One potential trader versus all surviving teammates. Development only."""

from functools import partial

import numpy as np
from worldrevrole16 import degrees, main, prepare, rays, study


def select(d, past, age, live, k, roles, shots, base, angles, features, flags):
    elig = live & (roles == 4)
    n = len(d)
    rows = np.arange(n)
    assert (elig.sum(1) >= 2).all() and (past[:, :, 5][live] > 0).all()
    wall, fog = rays(d, past, (age - 16) / 64)
    clear = (wall & ~fog & (past[:, :, 14, None] < 0.1))[rows, :, k]
    dist = np.linalg.norm(past[:, :, :3] - past[rows, k, None, :3], axis=2)
    aim = degrees(past)[rows, :, k]

    def pick(score):
        ix = np.where(elig, score, np.inf).argmin(1)
        assert elig[rows, ix].all()
        return np.arange(10) == ix[:, None]

    nearest = pick(dist)
    aligned = pick(aim)
    # Prefer an open sightline, then aim alignment. Break exact ties by distance.
    selected = pick(aim + 200 * (~clear) + 1e-8 * dist)
    fired = shots > 0
    print(
        "candidate counts",
        np.bincount(elig.sum(1)),
        "selected fired",
        (selected & fired).sum(),
        "total fired",
        (elig & fired).sum(),
        "eligible",
        elig.sum(),
    )
    opts = {}

    def add(name, mask):
        changed = ~elig | mask
        pose = np.where(changed[:, :, None], angles, base)
        opts[name] = np.c_[features(pose), flags]

    add("none", False)
    add("all", True)
    add("nearest", nearest)
    add("aim", aligned)
    add("selected", selected)
    add("rest", ~selected)
    add("fired", fired)
    add("silent", ~fired)
    for seed in range(4):
        add(f"random{seed}", pick(np.random.default_rng(16 + seed).random(elig.shape)))
    return partial(compare, opts, nearest, selected, elig, fired)


def compare(
    opts,
    nearest,
    selected,
    elig,
    fired,
    split,
    masks,
    ids,
    full,
    u,
    slot,
    first,
    labels,
    truth,
    lag,
    y,
    design,
    p,
    report,
    calls,
):
    pairs = [
        ("all", "none"),
        ("nearest", "none"),
        ("all", "nearest"),
        ("selected", "none"),
        ("selected", "aim"),
        ("selected", "nearest"),
        ("all", "selected"),
        ("all", "rest"),
        ("fired", "none"),
        ("silent", "none"),
        ("all", "fired"),
        ("all", "silent"),
    ]
    scores = study(
        opts,
        split,
        masks,
        ids,
        full,
        u,
        slot,
        first,
        labels,
        truth,
        lag,
        y,
        design,
        p,
        report,
        calls,
        comparisons=pairs,
    )
    for task in scores["all"]:
        random = np.mean([scores[f"random{i}"][task] for i in range(4)], axis=0)
        report(task, "selected", "random_mean", scores["selected"][task], random)
        report(task, "nearest", "random_mean", scores["nearest"][task], random)
        report(task, "all", "random_mean", scores["all"][task], random)
    if split == "series":
        for name, mask in [("any", truth == 1), ("late", (truth == 1) & (lag >= 32))]:
            r = np.where(mask)[0]
            actor = first[r] // 10
            assert elig[r, actor].all()
            print(
                name,
                len(r),
                "nearest",
                nearest[r, actor].sum(),
                "selected",
                selected[r, actor].sum(),
                "random expectation",
                (1 / elig[r].sum(1)).sum(),
                "fired",
                fired[r, actor].sum(),
            )


if __name__ == "__main__":
    main(prepare=partial(prepare, selector=select), quarter=True, prefix="worldrevsingle16")
