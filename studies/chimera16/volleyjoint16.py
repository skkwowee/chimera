"""2,051 outcomes at one cutoff. None, a single kill or a legal ordered pair.

Collapse over the unknown kills to get eleven outcomes. A T or CT first
kill is followed by no kill, a repeat, another shooter on the same team,
a kill on the first shooter, or a different fight won by the other team.
The score for a second gun victim includes the no-second-kill outcome.
All likelihood components observe the same exclusions.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from volleyfirst16 import folds
from volleygrid16 import RUN, SAME, SECOND, TRADE, read, sequences
from volleyorder16 import project

STATE = 3 + 2 * np.select([SAME, RUN, TRADE], [0, 1, 2], default=3) + (I[:, None] // 5)
INDEX = np.eye(11, dtype="f")[STATE].reshape(2000, 11)
VICTIM = np.eye(10, dtype="f")[J[SECOND]].reshape(2000, 10)
RUNS = np.eye(3)[[0, 0, 0, 1, 2, 1, 2, 0, 0, 0, 0]]
NET = np.eye(5)[[2, 3, 1, 4, 0, 4, 0, 2, 2, 2, 2]]


def encode(t):
    n = len(t["r"])
    idx, w, a, b = sequences(t)
    once = (a >= 0) & (b < 0)
    twice = b >= 0
    col = (SECOND[a] == b[:, None]).argmax(1)
    code = np.select([once, twice], [1 + I[a] // 5, STATE[a, col]], default=0)
    target = np.zeros((n, 11))
    victim = np.zeros((n, 11))
    np.add.at(target, (idx, code), w)
    np.add.at(victim, (idx, np.where(twice, J[b], 10)), w)
    np.testing.assert_allclose(target.sum(1), 1)
    np.testing.assert_allclose(victim.sum(1), 1)
    return target, victim


def collect(split, r):
    def get(key):
        with np.load(OUT / f"volley{key}-{split}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            return dict(f)

    return get("first"), get("follow"), get("order")


def scores(p, v):
    return dict(state=p, net=p @ NET, sweep=p @ RUNS, victim=v)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    with np.load(OUT / "volleyorder-context-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        context = dict(f)
    target = scores(*encode(t))
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, _ = folds(d, r, n, split)
        h, q, par = collect(split, r[use])
        c = {k: v[use] for k, v in context.items()}
        count = use.sum()
        modes = ["full", "pool", "peer", "reuse"]
        if split == "strict":
            modes += ["wrong", "role", "plain"]
        out = {k: np.zeros((count, 11)) for k in modes}
        victims = {k: np.zeros((count, 11)) for k in modes}
        two = np.empty((count, 50, 40), "f")
        single = np.empty((count, 50))
        for start in range(0, count, 384):
            idx = np.arange(start, min(start + 384, count))
            i = idx[:, None]
            k = np.arange(50)[None]
            base = project(c, par["full"], i, k)
            for name in modes:
                first = h["peer" if name == "peer" else "full"][idx]
                more = q["pool" if name == "pool" else "full"][idx]
                if name == "reuse":
                    val = first[:, SECOND]
                    rank = val / val.sum(2, keepdims=True).clip(min=1e-20)
                elif name in ("wrong", "role", "plain"):
                    rank = project(c, par[name], i, k, name == "wrong")
                else:
                    rank = base
                stop = first[:, :50] * (1 - more)
                joint = rank * (first[:, :50] * more).astype("f")[:, :, None]
                if name == "full":
                    single[idx] = stop
                    two[idx] = joint
                flat = joint.reshape(len(idx), 2000)
                y = flat @ INDEX
                y[:, 0] = first[:, 50]
                y[:, 1:3] = stop.reshape(-1, 2, 25).sum(2)
                out[name][idx] = y
                vv = flat @ VICTIM
                victims[name][idx] = np.c_[vv, stop.sum(1) + first[:, 50]]
            if start % 7680 == 0:
                print(split, start, flush=True)
        for bank in (out, victims):
            for value in bank.values():
                np.testing.assert_allclose(value.sum(1), 1, atol=1e-6)
        np.savez(
            OUT / f"volleyjoint-{split}-local.npz", r=r[use], single=single, two=two, victim=victims["full"], **out
        )
        metrics = {name: scores(p, victims[name]) for name, p in out.items()}
        groups = dict(all=use)
        if split == "strict":
            groups.update(core=r < n, extra=r >= n, unique=~t["alt"] & ~t["last"])
        for scope, mask in groups.items():
            frame = d.iloc[r[mask]]
            w = np.ones(len(frame)) / len(frame)
            for task, y in target.items():
                err = {k: ((v[task][mask[use]] - y[mask]) ** 2).sum(1) for k, v in metrics.items()}
                new = err["full"]
                for ref, old in err.items():
                    if ref == "full":
                        continue
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            ref=ref,
                            n=len(frame),
                            base=w @ old,
                            brier=w @ new,
                            gain=w @ (old - new),
                            **compare(frame, old - new, w),
                        )
                    )
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "volleyjoint.csv", index=False)
    print(df.query("scope=='all' and split=='strict' and ref=='reuse'").iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
