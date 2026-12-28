"""Two observed movement windows before an observed kill. Development only."""

from functools import partial

import numpy as np
from worldkillrays16 import main, pose, trigger, visibility


def movement(d, r, q, tick, current, prior, past, matched, peer, u, i, j, bank, base, earlier):
    rays, context, _, _ = visibility(d, r, q, tick, current, prior, past, matched, peer, u, i, j, bank, base)
    old = past[:, :, :2] - earlier[:, :, :2]
    new = current[:, :, :2] - past[:, :, :2]

    def length(z):
        return np.linalg.norm(z, axis=2)

    good = (
        matched[:, None]
        & (current[:, :, 5] > 0)
        & (past[:, :, 5] > 0)
        & (earlier[:, :, 5] > 0)
        & (length(old) <= 100)
        & (length(new) <= 100)
    )
    assert (peer[u, i] != i).all() and (peer[u, j] != j).all()
    # Missing windows get an explicit indicator and no kinematic measurements.
    keep = good & good[q[:, None], peer]

    def encode(prev):
        a, b = length(prev), length(new)
        cosine = (prev * new).sum(2) / (a * b).clip(1)
        slow = (a - b).clip(0) / 60
        reverse = np.where((a >= 10) & (b >= 10), (-cosine).clip(0), 0)
        return np.stack([keep, b / 60, a / 60, slow, reverse], 2) * keep[:, :, None]

    actual = encode(old)
    swapped = encode(old[q[:, None], peer])
    np.testing.assert_array_equal(actual[:, :, :2], swapped[:, :, :2])
    print(
        "valid, slowdown >=20, reverse >=.5",
        keep.sum(),
        (actual[:, :, 3] >= 1 / 3).sum(),
        (actual[:, :, 4] >= 0.5).sum(),
        flush=True,
    )

    def pair(z):
        return np.c_[z[u, i], z[u, j]]

    both = np.c_[rays["full"], rays["motion"][:, 30:32]]

    def add(z):
        return np.c_[both, pair(z)]

    features = {key: rays[key] for key in ("refresh", "updated", "frozen", "full", "motion")}
    features.update(
        both=both,
        speed=add(actual[:, :, :2]),
        speeds=add(actual[:, :, :3]),
        slow=add(actual[:, :, :4]),
        turn=add(actual),
        peer=add(swapped),
        attacker=np.c_[both, actual[u, i], actual[u, j, :2]],
        victim=np.c_[both, actual[u, i, :2], actual[u, j]],
    )
    tests = [("both", "full"), ("both", "motion"), ("speed", "both"), ("speeds", "speed"), ("slow", "speeds")] + [
        ("turn", key) for key in ("full", "both", "speed", "speeds", "slow", "peer", "attacker", "victim")
    ]
    values = [("turn", "direct"), ("turn", "full"), ("turn", "both")]

    # Equipment fields are proxies. A positive clip alone does not establish ability to fire.
    def loadout(state):
        ammo = state[:, :, 8].clip(0, 30)
        return np.stack(
            [state[:, :, 5] / 100, state[:, :, 6] / 100, ammo / 30, ammo > 0, state[:, :, 9], state[:, :, 10]], 2
        )

    equipment = loadout(current)
    features.update(
        health=add(equipment[:, :, :2]),
        weapon=add(equipment[:, :, 2:]),
        ready=add(equipment),
        prior=add(loadout(past)),
        other=add(equipment[q[:, None], peer]),
        combined=add(np.concatenate([actual, equipment], 2)),
    )
    tests.extend(
        [("ready", key) for key in ("both", "health", "weapon", "prior", "other", "combined")]
        + [("health", "both"), ("weapon", "both")]
    )
    values.extend([("ready", "direct"), ("ready", "both"), ("combined", "ready")])
    summary = np.zeros((len(q), 5))
    np.maximum.at(summary, u, actual[u, i])
    players = np.zeros(current.shape[:2], bool)
    players[u, i] = True
    # Orient the difference to the trigger shooter using the repeat-role indicator.
    firing_team = np.empty(len(q), int)
    repeat = both[:, 6] > 0
    assert len(np.unique(u[repeat])) == len(q)
    firing_team[u[repeat]] = i[repeat] // 5
    same = np.arange(10) // 5 == firing_team[:, None]
    diff = (equipment * (players * np.where(same, 1, -1))[:, :, None]).sum(1)
    return features, np.c_[context, summary, diff], tests, values


if __name__ == "__main__":
    main(partial(trigger, pose=partial(pose, history=True, extension=movement), output="worldkillbrake16"), edges=True)
