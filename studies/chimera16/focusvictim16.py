"""Outcome labels only. Focal firearm HP damage in ticks +1..64 versus
targets damaged by a living, recently firing teammate at ages 0..31.
Historical contact links include all HP damage types, so a matching target
does not imply a particular shot hit it. Never infer a target from aim or
firing alone. Same takes precedence for multi-target windows. Different
means no matching recorded damage, including when no ally hit anyone.
"""

import numpy as np
from history16 import DEST, OUT


def masks(r, j):
    r, j = np.asarray(r, int), np.asarray(j, int)
    assert r.ndim == 1 and r.shape == j.shape and (r >= 0).all() and ((j >= 0) & (j < 10)).all()
    live = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, -1, :, 5] > 0
    slot = np.arange(10)
    mates = (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -1] > 0
    ally = mates & live & fire
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -1]
    target = (prior & ally[:, :, None]).any(1)
    tick = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, j, :, 0]
    hit = (tick > 0) & (tick <= 64)
    assert not ((target | hit) & (slot // 5 == j[:, None] // 5)).any()
    return ally, target, hit


def labels(r, j):
    _, target, hit = masks(r, j)
    same = (target & hit).any(1)
    any_hit = hit.any(1)
    return dict(same=same, different=any_hit & ~same, any=any_hit)


if __name__ == "__main__":
    from history16 import development, load_forecasts
    from quietmate16 import features
    from quietpeek16 import design

    d, h, _, _ = development()
    r, j, _ = design(d, h)
    active = features(h, r, j)["near"][:, 0] > 0
    r, j = r[active], j[active]
    ally, target, hit = masks(r, j)
    assert ally.any(1).all()
    y = labels(r, j)
    exact = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, j, :, 0]
    np.testing.assert_array_equal(hit, (exact > 0) & (exact <= 64))
    age, victim = np.load(OUT / "spraypast-local.npy", mmap_mode="r")[r, :, :2].transpose(2, 0, 1)
    latest = ally & (age > 0) & (age <= 32)
    confirmed = (latest & np.take_along_axis(hit, victim, axis=1)).any(1)
    assert not (confirmed & ~y["same"]).any()
    n = len(load_forecasts()[0])
    for name, m in dict(scored=r < n, extra=r >= n).items():
        print(
            name,
            m.sum(),
            {k: v[m].sum() for k, v in y.items()},
            "confirmed",
            confirmed[m].sum(),
            "mixed",
            (y["same"] & (hit & ~target).any(1) & m).sum(),
            "no prior target",
            (y["different"] & ~target.any(1) & m).sum(),
        )
