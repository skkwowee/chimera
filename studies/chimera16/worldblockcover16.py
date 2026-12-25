"""Moving into a sight line with or without teammate cover. Development only."""

from functools import partial

import numpy as np
from worldblocked16 import project
from worldnewhit16 import main as run


def study(views, baseline, u, s, v, rev, peer, aim, now):
    # Only one participant moves in these extra rays. Keep the same actor moving on reverse rays.
    a, b = views["shooter"], views["target"]
    push = np.c_[a, b[rev]]
    expose = np.c_[b, a[rev]]
    both = np.c_[baseline, push, expose]
    index = np.full((len(now), 10, 10), -1)
    index[u, s, v] = np.arange(len(u))
    other = index[u, s, peer[u, v]]
    assert (other >= 0).all()
    ally = 5 * (s[:, None] // 5) + np.arange(5)
    helper = index[u[:, None], ally, v[:, None]]
    ok = (helper >= 0) & (ally != s[:, None])
    opening = views["full"] | views["full"][rev]

    def support(key):
        access = views[key][helper] & ok[:, :, None]
        count = access.sum(1)
        pressure = (access * aim[helper][:, :, None]).sum(1)
        # Coverage can matter even if the pair never projects into sight.
        z = np.c_[count.mean(1), pressure.mean(1), (count * opening).max(1), (pressure * opening).max(1)]
        return np.c_[z, z[rev]]

    cover = support("full")
    fixed = support("still")
    designs = {
        "baseline": baseline,
        "push": np.c_[baseline, push],
        "expose": np.c_[baseline, expose],
        "both": both,
        "full": np.c_[both, cover],
        "static": np.c_[both, fixed],
        "wrong": np.c_[both, cover[other]],
    }
    tests = (
        [("full", key) for key in ["baseline", "both", "static", "wrong"]]
        + [("both", key) for key in ["baseline", "push", "expose"]]
        + [("push", "baseline"), ("expose", "baseline")]
    )
    return designs, tests


if __name__ == "__main__":
    run(partial(project, study=study), "worldblockcover16", direction=True)
