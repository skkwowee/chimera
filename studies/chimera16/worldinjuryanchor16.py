"""Friendly telemetry versus hidden opponent features for delayed replies. Development only."""

import numpy as np
from worldinjurydelayed16 import main, rotate


def build(x, old, after, past, j, u, s, count, total):
    q = np.arange(len(j))
    sign = np.where(j < 5, 1, -1)
    team = np.arange(10) // 5 == j[:, None] // 5
    assert team[u, s].all() and (s != j[u]).all()
    alive = team & (after[:, :, 5] > 0)
    common = np.c_[
        np.ones(len(q)),
        sign,
        count,
        alive.sum(1),
        np.where(alive, after[:, :, 5], 0).sum(1) / 100,
        x[q, j, 5] / 100,
        after[q, j, 5] / 100,
        after[q, j, 5] == 0,
        past[q, j, 0],
        past[q, j, 2],
    ]
    player = np.c_[
        common[u], x[u, s, 5] / 100, x[u, s, 7] / 4500, x[u, s, 8].clip(0, 30) / 30, x[u, s, 9:11], past[u, s, 2]
    ]

    def heading(f, slot):
        yaw, pitch = np.deg2rad(f[u, slot, 3:5]).T
        return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]

    def relative(f):
        delta = f[u, j[u], :3] - f[u, s, :3]
        dist = np.linalg.norm(delta, axis=1).clip(1)
        a = heading(f, s)
        b = heading(f, j[u])

        def angular(g):
            error = np.arccos(((a * g).sum(1) / np.linalg.norm(g, axis=1).clip(1)).clip(-1, 1))
            return np.c_[error, np.exp(-4 * error)]

        spacing = np.c_[dist / 1000, np.exp(-dist / 450), abs(delta[:, 2]) / 100]
        return spacing, angular(delta), np.c_[angular(delta + 500 * b), angular(b)]

    spacing, align, project = relative(x)
    prior, stale, old_proj = relative(old)
    ok = (old[u, s, 5] > 0) & (old[u, j[u], 5] > 0)
    delta = (np.c_[spacing, align, project] - np.c_[prior, stale, old_proj]) * ok[:, None]
    swap = rotate(u)
    np.testing.assert_array_equal(u, u[swap])
    anchor = np.c_[player, spacing, align]
    allx = np.c_[anchor, project, delta]
    designs = dict(
        self=player,
        space=np.c_[player, spacing],
        aim=anchor,
        project=np.c_[anchor, project],
        full=allx,
        wrong=np.c_[player, spacing, align[swap]],
        peer=np.c_[anchor, project[swap], delta[swap]],
        stale=np.c_[player, prior, stale],
    )
    direct = np.c_[common, np.column_stack([total(a * sign[u]) for a in allx[:, common.shape[1] :].T])]
    return designs, direct


def study(spectator, x, old, after, past, j, u, s, count, total):
    args = (j, u, s, count, total)
    bank, direct = build(x, old, after, past, *args)
    # Poison enemy telemetry and the entire directed-hit field. Neither can enter the friendly design.
    enemy = np.arange(10) // 5 != j[:, None] // 5
    masked = [np.where(enemy[:, :, None], np.nan, f) for f in (x, old, after, past)]
    masked[-1][:, :, 1] = np.nan
    audit, check = build(*masked, *args)
    for key in bank:
        np.testing.assert_array_equal(bank[key], audit[key])
        assert np.isfinite(bank[key]).all()
    np.testing.assert_array_equal(check, direct)
    assert np.isfinite(direct).all()
    # Explicit spectator controls only.
    bank["observer"] = spectator["full"]
    bank["observerAim"] = spectator["aim"]
    bank["combined"] = np.c_[spectator["full"], bank["full"][:, -18:]]
    tests = [
        ("space", "self"),
        ("aim", "space"),
        ("aim", "wrong"),
        ("aim", "stale"),
        ("project", "aim"),
        ("full", "project"),
        ("full", "peer"),
        ("full", "self"),
        ("observer", "full"),
        ("observer", "observerAim"),
        ("combined", "observer"),
        ("combined", "full"),
    ]
    return bank, tests, direct


if __name__ == "__main__":
    main(study, "worldinjuryanchor16")
