"""Factorial kill-tick location and orientation updates on the full trigger cohort. Development only."""

from functools import partial

import numpy as np
from competition16 import degrees
from crocoitefeedraw16 import OFF, ROOT
from worldkilltrigger16 import main, trigger


def pose(d, r, q, tick, shooter, lost, state, peer, u, i, j, clear, features, base, *, extension=None, history=False):
    np.testing.assert_array_equal(OFF[3:5], [-1, 0])
    current = state.copy()
    past = state.copy()
    earlier = state.copy()
    np.testing.assert_array_equal(OFF[:2], [-32, -16])
    prior = state.copy()
    matched = np.zeros(len(q), bool)
    for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            lookup = {key: m for m, key in enumerate(zip(z["r"], z["t"], z["p"], z["w"], strict=True))}
            poses = z["x"][:, [0, 1, 3, 4]]
            for row in ids:
                idx = lookup.get((r[row], tick[row], shooter[row], lost[row]))
                if idx is None:
                    continue
                earlier[row], past[row], old, new = poses[idx]
                before = state[row, :, 5] > 0
                after = before.copy()
                after[lost[row]] = False
                np.testing.assert_array_equal(old[:, 5] > 0, before)
                np.testing.assert_array_equal(new[:, 5] > 0, after)
                current[row] = new
                prior[row] = old
                matched[row] = True
    print("Matched kill tick", matched.sum(), "of", len(q), flush=True)
    assert matched.mean() > 0.9
    frozen = features["refresh"]

    def replace(position, angles):
        body = position.copy()
        body[:, :, 3:5] = angles
        align = np.exp(-degrees(body) / 16)
        z = frozen.copy()
        z[:, 16] = np.exp(-np.linalg.norm(body[u, i, :3] - body[u, j, :3], axis=1) / 600)
        z[:, 19] = align[u, i, j]
        z[:, 20] = align[u, i, j] * clear[u, i, j]
        z[:, 21] = align[u, j, i] * clear[u, j, i]
        z[:, 31] = z[:, 30] * align[u, i, j]
        return z

    old = state[:, :, 3:5]
    aim = current[:, :, 3:5]
    np.testing.assert_allclose(replace(state, old), frozen, atol=1e-6)
    delta = (aim - old + 180) % 360 - 180
    rotated = old + delta[q[:, None], peer]
    rotated[:, :, 1] = rotated[:, :, 1].clip(-89, 89)
    full = replace(current, aim)

    def subset(mask):
        return replace(current, np.where(mask[:, :, None], aim, old))

    leader = np.arange(10) == shooter[:, None]
    foe = np.arange(10) // 5 != shooter[:, None] // 5
    bank = dict(
        refresh=frozen,
        updated=features["updated"],
        frozen=features["frozen"],
        exact=full,
        position=replace(current, old),
        orientation=replace(state, aim),
        prior=replace(prior, prior[:, :, 3:5]),
        wrong=replace(current, rotated),
        leader=subset(leader),
        responders=subset(foe),
    )
    for z in bank.values():
        assert np.isfinite(z).all()
    for key in ("exact", "position", "orientation", "prior", "wrong"):
        np.testing.assert_allclose(bank[key][~matched[u]], frozen[~matched[u]], atol=1e-6)
    tests = [("exact", name) for name in bank if name not in ("exact", "updated", "frozen")] + [
        ("position", "refresh"),
        ("orientation", "refresh"),
        ("responders", "leader"),
    ]
    values = [("exact", "direct"), ("exact", "refresh"), ("exact", "position")]
    summary = np.zeros((len(q), 5))
    np.maximum.at(summary, u, full[:, [16, 19, 20, 21, 31]])
    if extension is not None:
        return extension(
            d,
            r,
            q,
            tick,
            current,
            prior,
            past,
            matched,
            peer,
            u,
            i,
            j,
            bank,
            np.c_[base, summary],
            *((earlier,) if history else ()),
        )
    return bank, np.c_[base, summary], tests, values


if __name__ == "__main__":
    main(partial(trigger, pose=pose, output="worldkillpose16"), edges=True)
