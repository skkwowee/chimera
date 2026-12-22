"""Unakite. Does a new read anticipate a different fight or its winner?

Recombine P(any named break), P(unordered pair | named) and
P(direction | pair) without using observed events. Change one factor
at a time, both first and last. Retain the null in summed Brier.
Direction uses the chance the T player kills the CT player. Conditional
binary direction is diagnostic only, on the realized matchup. Also
separate pairs who were recently active or had some estimated direct
vision, and the retrospective lead until either player's next shot or
HP exchange. These cuts are not usable future trigger rules.
"""

import numpy as np
import pandas as pd
from rubyscore16 import SPLITS, bootstrap, development, load, targets, unpack
from unakitescore16 import OUT, contacts, previous, read


def components(q):
    x = unpack(q)[:, :, :, :5].sum((1, 4)).astype(float)
    # Victim slot followed by source's team-local slot.
    ct = x[:, :5].reshape(-1, 25)
    attack = x[:, 5:].transpose(0, 2, 1).reshape(-1, 25)
    fight = ct + attack
    anygun = fight.sum(1, keepdims=True)
    assert (anygun > 0).all()
    return (anygun, fight / anygun, np.divide(attack, fight, out=np.full_like(attack, 0.5), where=fight > 0))


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    prev = previous(z)
    recent, future = contacts(z)
    rows = []
    for s in SPLITS:
        states = {}
        for key in ("prior", "fresh", "laneonly") + (
            ("hero", "allies", "rivals", "events", "nosignal", "wrongsignal") if s == "strict" else ()
        ):
            i, q, _ = read(z, s, key)
            g = np.flatnonzero(i != prev[i])
            j = i[g]
            states[key] = components(q[g])
        r = np.arange(len(j))
        a = t["source"][j]
        v = t["victim"][j]
        target = a < 5
        named = a < 10
        tside = np.where(target, a, v).clip(0, 4)
        ct = np.where(target, v, a).clip(5, 9)
        pair = tside * 5 + ct - 5
        truth = np.where(named, pair + 25 * target, 50)

        def loss(m, f, p, r=r, truth=truth):
            y = np.c_[m * f * (1 - p), m * f * p, 1 - m]
            np.testing.assert_allclose(y.sum(1), 1, atol=1.0e-6)
            return 1 + (y * y).sum(1) - 2 * y[r, truth]

        base = states["prior"]
        full = states["fresh"]
        stat = bootstrap(d, z["r"][j])

        def entry(scope, ref, model, a, b, stat, s=s):
            rows.append(
                dict(split=s, scope=scope, ref=ref, model=model, n=len(a), base=a.mean(), score=b.mean(), **stat(a - b))
            )

        for h, name in enumerate(("occurrence", "matchup", "direction")):
            only = list(base)
            only[h] = full[h]
            other = list(full)
            other[h] = base[h]
            entry("first", "prior", name, loss(*base), loss(*only), stat)
            entry("last", "except_" + name, "fresh", loss(*other), loss(*full), stat)
        # Compare direction at the same probability for each unordered pair.
        for key, state in states.items():
            if key == "fresh":
                continue
            entry("fixed", key, "fresh", loss(*full[:2], state[2]), loss(*full), stat)
        nextact = np.minimum(future[j, tside], future[j, ct])
        shooting = recent[j, tside] | recent[j, ct]
        sight = (z["geom"][j, 1, tside, ct, 3] + z["geom"][j, 1, ct, tside, 3]) > 0
        nextact = np.minimum(nextact, t["lag"][j])
        for name, subset in dict(
            named=named,
            active=shooting,
            quiet=~shooting,
            open=sight,
            screened=~sight,
            quarter=nextact >= 16,
            half=nextact >= 32,
            second=nextact >= 64,
        ).items():
            good = np.flatnonzero(named & subset)
            if len(good) < 2:
                continue
            stat = bootstrap(d, z["r"][j[good]])

            def direction(p, target=target, good=good, pair=pair):
                return (target[good] - p[2][good, pair[good]]) ** 2

            for key, state in states.items():
                if key == "fresh":
                    continue
                entry(name, key, "fresh", direction(state), direction(full), stat)
            entry(name, "coin", "fresh", np.full(len(good), 0.25), direction(full), stat)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "unakitefight.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and (ref=='prior' or scope=='last')").to_string(index=False))


if __name__ == "__main__":
    main()
