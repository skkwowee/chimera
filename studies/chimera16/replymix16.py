"""Marginalize first-kill timing for each candidate, then all ordered gun kills.

The pooled version retains direct five-second mass on each named first
kill, then allocates that mass to predicted time bins for that link.
A timed sensitivity uses the native bin masses. Condition the reply on
the first link and interval. Rank legal follow-up links given the first.
No additional death past the second is predicted. Evaluate on all clocks.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from volleyfirst16 import folds
from volleygrid16 import read
from volleyjoint16 import INDEX, NET, RUNS, VICTIM, encode
from volleyorder16 import project


def load(name, split, r):
    with np.load(OUT / f"{name}-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        return dict(f)


def make(split, r, c):
    h = load("replyhazard", split, r)
    trig = load("triggerjoint", split, r)
    order = load("replyorder", split, r)["full"]
    old = load("volleyorder", split, r)["full"]
    inputs = dict(
        trigger=("pooled", "old", False),
        order=("pooled", "old", True),
        follow=("pooled", "full", False),
        flat=("pooled", "flat", True),
        timed=("timed", "full", True),
        full=("pooled", "full", True),
    )
    if split == "strict":
        inputs.update({k: ("pooled", k, True) for k in ["back", "wrong", "reverse"]})
    n = len(r)
    two = np.empty((n, 50, 40), "f")
    single = np.empty((n, 50))
    states = {name: np.zeros((n, 11)) for name in inputs}
    victims = {name: np.zeros((n, 11)) for name in inputs}
    for start in range(0, n, 384):
        idx = np.arange(start, min(n, start + 384))
        rank = [project(c, v, idx[:, None], np.arange(50)[None]) for v in [old, order]]
        for name, (first, follow, use) in inputs.items():
            p = trig[first][idx]
            more = h[follow][idx]
            stop = p[:, :50] * (1 - more)
            both = (p[:, :50] * more).astype("f")[:, :, None] * rank[use]
            flat = both.reshape(len(idx), 2000)
            val = flat @ INDEX
            val[:, 0] = p[:, 50]
            val[:, 1:3] = stop.reshape(-1, 2, 25).sum(2)
            states[name][idx] = val
            victims[name][idx] = np.c_[flat @ VICTIM, p[:, 50] + stop.sum(1)]
            if name == "full":
                single[idx] = stop
                two[idx] = both
    np.testing.assert_allclose(single + two.sum(2), trig["pooled"][:, :50], atol=1e-6)
    with np.load(OUT / f"volleyjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        states["volley"] = f["full"]
        victims["volley"] = f["victim"]
    for p in states.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.savez(OUT / f"replymix-{split}-local.npz", r=r, single=single, two=two, victim=victims["full"], **states)
    states["direct"] = load("replydirect", split, r)["direct"]
    states["simple"] = load("volleydirect", split, r)["direct"]
    return states, victims


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    y, v = encode(t)
    with np.load(OUT / "volleyorder-context-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        context = dict(f)
    rows = []

    def group(*ids):
        return np.eye(11)[:, list(ids)].sum(1, keepdims=True)

    targets = dict(
        state=np.eye(11),
        net=NET,
        sweep=RUNS,
        two=group(*range(3, 11)),
        repeat=group(3, 4),
        trade=group(7, 8),
        reply=group(7, 8, 9, 10),
        victim=None,
    )
    for split in ["strict", "maps", "teams", "extra"]:
        use, _ = folds(d, r, n, split)
        states, victims = make(split, r[use], {k: q[use] for k, q in context.items()})
        frame = d.iloc[r[use]]
        wt = np.ones(len(frame)) / len(frame)
        for task, mat in targets.items():
            truth = v[use] if mat is None else y[use] @ mat
            prob = victims if mat is None else {k: q @ mat for k, q in states.items()}
            loss = {k: ((q - truth) ** 2).sum(1) for k, q in prob.items()}
            for name, ref in [("full", k) for k in prob if k != "full"] + [("order", "trigger"), ("follow", "trigger")]:
                gain = loss[ref] - loss[name]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(frame),
                        base=wt @ loss[ref],
                        brier=wt @ loss[name],
                        gain=wt @ gain,
                        **compare(frame, gain, wt),
                    )
                )
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replymix.csv", index=False)
    print(df.query("split=='strict' and ref=='trigger' and model=='full'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
