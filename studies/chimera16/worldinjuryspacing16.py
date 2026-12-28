"""Spacing, orientation and screened access to the injured teammate. Development only."""

import numpy as np
from worldinjuryanchor16 import build
from worldinjurydelayed16 import main, rotate


def study(spectator, x, old, after, past, j, u, s, count, total, direct, rays, base):
    friendly, _ = build(x, old, after, past, j, u, s, count, total)
    obs = spectator["full"]
    np.testing.assert_array_equal(obs[:, : base.shape[1]], base[u])
    extra = friendly["full"][:, friendly["self"].shape[1] :]
    assert extra.shape[1] == 18
    space, align, project, parallel, ds, da, dp, dh = np.split(extra, [3, 5, 7, 9, 12, 14, 16], axis=1)
    np.testing.assert_array_equal(space, friendly["space"][:, -3:])
    peer = rotate(u)
    np.testing.assert_array_equal(u, u[peer])
    same = np.c_[obs, space, ds]
    facing = np.c_[same, align, da]
    view = np.c_[project, dp]
    heading = np.c_[parallel, dh]
    combined = np.c_[obs, extra]

    def lane(h):
        clear, smoke = rays[h][u, s, j[u]].T
        assert not (clear & smoke).any()
        return np.c_[clear | smoke, smoke].astype(float)

    access = lane(-1)
    prior = lane(-16)
    variants = dict(
        observer=obs,
        space=np.c_[obs, space],
        wrong=np.c_[obs, space[peer]],
        dynamic=same,
        aim=facing,
        project=np.c_[facing, view],
        parallel=np.c_[facing, heading],
        full=combined,
        swap=np.c_[facing, view[peer], heading[peer]],
        wall=np.c_[combined, access[:, 0]],
        line=np.c_[combined, access],
        stale=np.c_[combined, prior],
        peer=np.c_[combined, access[peer]],
        compact=np.c_[obs, space, access],
    )
    tests = [
        ("space", "observer"),
        ("space", "wrong"),
        ("dynamic", "space"),
        ("aim", "dynamic"),
        ("project", "aim"),
        ("parallel", "aim"),
        ("full", "project"),
        ("full", "swap"),
        ("full", "space"),
        ("full", "observer"),
        ("wall", "full"),
        ("line", "wall"),
        ("line", "full"),
        ("line", "stale"),
        ("line", "peer"),
        ("compact", "line"),
        ("compact", "space"),
    ]
    # Both winner fits use the same spectator panel and signed sums over quiet responders.
    sign = np.where(j < 5, 1, -1)
    # The original direct panel already pools the final ten observer aim and motion features.
    np.testing.assert_allclose(direct[:, -10:], np.column_stack([total(sign[u] * a) for a in obs[:, -10:].T]))
    features = np.c_[obs[:, base.shape[1] + 1 : -10], extra, access]
    matched = np.c_[direct, np.column_stack([total(sign[u] * a) for a in features.T])]
    return variants, tests, matched


if __name__ == "__main__":
    main(study, "worldinjuryspacing16", paired=True)
