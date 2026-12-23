"""Independent dense exponential reference on small marked rosters."""

from itertools import product

import numpy as np
from crocoiteeuclaseindigopath16 import SIDE, compile_process, predict
from scipy.linalg import expm


def dense(live, killer, rate, sham):
    slots = np.flatnonzero(live)
    start = tuple(slots)
    states = [
        (tuple(slots[np.array(flag)]), last)
        for flag in product((True, False), repeat=len(slots))
        for last in slots[np.array(flag)]
        if not all(flag)
    ]
    states.append((start, -1))
    ids = {a: i for i, a in enumerate(states)}
    p = np.zeros(len(states) + 3)
    p[len(states) - 1] = 1
    out = np.zeros(38)
    for h in range(4):
        q = np.zeros((len(p), len(p)))
        for j, (actors, last) in enumerate(states):
            mark = last
            if sham and last >= 0:
                mark = next(k for t in range(1, 6) if (k := last // 5 * 5 + (last + t) % 5) in actors)
            for i in actors:
                for v in actors:
                    if i // 5 == v // 5:
                        continue
                    nxt = tuple(a for a in actors if a != i), v
                    k = ids[nxt]
                    role = 0 if last < 0 else 2 if mark == i else 3 if mark == v else 1
                    w = rate[i, v % 5, h, role]
                    q[j, k] += w
                    q[j, j] -= w
                    if len(actors) == len(slots) - 1:
                        q[j, -3:] += w * np.array([i == last, v == last, True])
        p = p @ expm(q)
        out[34 + h] = sum(p[j] for j, (actors, _) in enumerate(states) if killer not in actors)
    out[31:34] = p[-3:]
    for j, (actors, _) in enumerate(states):
        if not p[j]:
            continue
        killed = list(set(start) - set(actors))
        assert actors
        out[killed] += p[j]
        out[15 + int(SIDE[killed].sum())] += p[j]
        out[21 + min(len(killed), 2)] += p[j]
        if len({i // 5 for i in killed}) == 2:
            out[24] += p[j]
        out[25 + min(len(killed), 5)] += p[j]
    return out


def main():
    call = compile_process()
    rng = np.random.default_rng(431)
    for slots in ([0, 5], [3, 6, 8], [0, 4, 5, 9], [1, 2, 3, 6, 7]):
        live = np.isin(np.arange(10), slots)
        for killer in (slots[0], slots[-1]):
            rates = rng.uniform(0, 0.5, (10, 5, 4, 4))
            rivals = 5 * (1 - np.arange(10)[:, None] // 5) + np.arange(5)
            rates *= (live[:, None] & live[rivals])[:, :, None, None]
            rates[:, :, 1] = 0
            for sham in (False, True):
                test = predict(call, rates[None], live[None], np.array([killer]), sham)
                np.testing.assert_allclose(test[0], dense(live, killer, rates, sham), atol=1e-9, rtol=0)
    print("16 dense comparisons passed")


if __name__ == "__main__":
    main()
