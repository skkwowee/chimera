"""Check uniformization against a separate dense matrix exponential
on small synthetic rosters, including competing responders."""

from itertools import product

import numpy as np
from crocoiteeuclasehelixlaw16 import SIDE, compile_process, predict
from scipy.linalg import expm


def dense(live, killer, first, later):
    slots = np.flatnonzero(live)
    start = tuple(slots)
    states = [
        (tuple(slots[np.array(flag)]), tag)
        for flag in product((True, False), repeat=len(slots))
        for tag in (-1, *slots)
        if (killer in slots[np.array(flag)]) == (tag == -1)
    ]
    ids = {a: i for i, a in enumerate(states)}
    p = np.zeros(len(states))
    p[ids[start, -1]] = 1
    out = np.zeros(35 + first.shape[2])
    for h in range(first.shape[2]):
        q = np.zeros((len(p), len(p)))
        for j, (actors, tag) in enumerate(states):
            rate = first if actors == start else later
            for i in actors:
                for v in actors:
                    if i // 5 == v // 5:
                        continue
                    nextstate = tuple(a for a in actors if a != i), v if i == killer else tag
                    k = ids[nextstate]
                    q[j, k] += rate[i, v % 5, h]
                    q[j, j] -= rate[i, v % 5, h]
        p = p @ expm(q)
        out[35 + h] = sum(p[j] for j, (actors, _) in enumerate(states) if killer not in actors)
    for j, (actors, tag) in enumerate(states):
        if not p[j]:
            continue
        killed = list(set(start) - set(actors))
        assert actors
        out[killed] += p[j]
        out[15 + int(SIDE[killed].sum())] += p[j]
        out[31 + min(len(killed), 2)] += p[j]
        if len({i // 5 for i in killed}) == 2:
            out[34] += p[j]
        if tag >= 0:
            out[21 + tag % 5] += p[j]
            if tag in killed:
                out[26 + tag % 5] += p[j]
    return out


def main():
    call = compile_process()
    rng = np.random.default_rng(942)
    for slots in ([0, 5], [3, 6, 8], [0, 4, 5, 9], [1, 2, 3, 6, 7]):
        live = np.isin(np.arange(10), slots)
        for killer in (slots[0], slots[-1]):
            rates = rng.uniform(0, 0.5, (2, 10, 5, 4))
            rivals = 5 * (1 - np.arange(10)[:, None] // 5) + np.arange(5)
            rates *= (live[:, None] & live[rivals])[None, :, :, None]
            rates[:, :, :, 1] = 0
            for first, later in ((rates[0], rates[0]), tuple(rates)):
                test = predict(call, first[None], live[None], np.array([killer]), later[None])
                np.testing.assert_allclose(test[0], dense(live, killer, first, later), atol=1e-9, rtol=0)
    print("16 matrix exponential comparisons passed")


if __name__ == "__main__":
    main()
