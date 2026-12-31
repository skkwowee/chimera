"""Trade retrieval under equal per-fold review budgets. Development spectator use only."""

from functools import partial

import numpy as np
import pandas as pd
from worldreturnclip16 import OUT, joint, main, study


def select(idx, rnd, a, b, limit):
    clips = {}
    used = 0
    chosen = []
    for j in idx:
        r = rnd[j]
        prev = clips.get(r, [])
        new = []
        for start, end in sorted(prev + [(a[j], b[j])]):
            if new and new[-1][1] >= start:
                new[-1] = (new[-1][0], max(end, new[-1][1]))
            else:
                new.append((start, end))
        cost = sum(h - l for l, h in new) - sum(h - l for l, h in prev)
        assert cost >= 0
        if used + cost <= limit:
            used += cost
            clips[r] = new
            chosen.append(j)
    windows = [(r, l, h) for r in sorted(clips) for l, h in clips[r]]
    assert sum(h - l for _, l, h in windows) == used
    return windows, chosen


def evaluate(d, u, i, z, y, delay, series, ids, rnd, t, start, end, order, score, lookup, *, killer):
    rng = np.random.default_rng(16)
    hits = order[y[order] < 10]
    # Keep the last death leading to each distinct return.
    unique = {}
    for j in hits:
        unique[rnd[j], t[j] + delay[j], killer[j]] = j
    events = np.sort(list(unique.values()))
    assert len(events) == 1922
    linked = np.zeros(len(d), bool)
    for j in events:
        k = lookup.get((rnd[j], t[j] + delay[j]))
        linked[j] = k is not None and y[k] < 10
    assert linked.sum() == 475
    a = np.maximum(start, t - 64)
    fixed = np.minimum(end, t + 320)
    aligned = np.minimum(end, t + delay + 64)
    chain_end = aligned.copy()
    for j in np.flatnonzero(linked):
        chain_end[j] = aligned[lookup[rnd[j], t[j] + delay[j]]]
    random = rng.random(len(d))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        p = joint(z, u, i, y, series, fold)
        actual = p[np.arange(len(y)), y]
        chronological = np.empty(len(y), int)
        chronological[order] = np.arange(len(order))
        policies = [
            ("forecast", order, p[:, 10], fixed),
            ("random", order, random, fixed),
            ("logged", events, random, fixed),
            ("aligned", events, random, aligned),
            ("chronological", events, chronological, aligned),
            ("surprise", events, actual, aligned),
            ("likely", events, -actual, aligned),
            ("short", events, delay + random, aligned),
            ("chain_first", events, chain_end - a + 1000 * (~linked) + random, chain_end),
        ]
        for seconds in (1, 2):
            for name, pool, key, b in policies:
                windows = []
                choices = []
                for f in np.unique(fold):
                    use = fold == f
                    limit = seconds * 64 * np.unique(rnd[use]).size
                    idx = pool[use[pool]]
                    idx = idx[np.argsort(key[idx], kind="stable")]
                    clips, take = select(idx, rnd, a, b, limit)
                    windows.extend(clips)
                    choices.extend(take)
                result = score(windows)
                assert result["seconds"] <= seconds * np.unique(rnd).size
                if pool is events:
                    assert result["empty"] == 0
                rows.append(
                    dict(
                        split=split,
                        budget=seconds * np.unique(rnd).size,
                        policy=name,
                        chosen=len(choices),
                        linked_selected=linked[choices].sum() if pool is events else -1,
                        **result,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("budget==1779").to_string(index=False))
    df.to_csv(OUT / "worldreturnbudget16_scores.csv", index=False, float_format="%.8f")


def bridge(d, u, i, k, *args):
    return study(d, u, i, k, *args, extension=partial(evaluate, killer=k))


if __name__ == "__main__":
    main(extension=bridge)
