"""Combine matched outcomes and unmatched risks for all ten players.

Exact integration over legal first-contact assignments, both time bins,
first damagers, and terminal states. Players not in any mutual exchange
can also die within the same five seconds. Given the matching, treat
their outcomes as independent of one another and of other pairs. These
are probabilities of sets of deaths, not globally consistent kill logs.

The held model is scored on every preplant pause. Compare the same
per-player risks without dependence and an independent direct model.
For the matched-only response, compare against earlier assignments,
time-blind conditional outcomes, reversed time and wrong support.
"""

import argparse

import numpy as np
import pandas as pd
from apexpay16 import CELL, LABEL, MASK, counts, load_law, state
from commitstrict16 import compare
from history16 import OUT, development
from latticekill16 import targets
from pulseassign16 import path as assign
from pulsekill16 import path as kills
from pulserest16 import path as rest
from strandfit16 import SPLITS


def path(split):
    return OUT / f"pulsemask-{split}-local.npz"


def actors(split):
    return OUT / f"pulsemask-{split}-actors-local.npy"


def masklaw(odds, q, unpaired):
    # The CT digits are free, occupied and alive, occupied and dead.
    # A T can stay unmatched and draw their own survival, or match
    # any free CT and draw one of four joint survival states.
    width = len(q)
    p = np.ascontiguousarray((odds[:, :, None] * q).transpose(1, 2, 0))
    f = np.zeros((3, 3, 3, 3, 3, 1, width))
    f[0, 0, 0, 0, 0, 0] = 1
    for i in range(5):
        h = 1 << i
        g = np.zeros((3, 3, 3, 3, 3, h * 2, width))
        prob = unpaired[:, i]
        g[..., :h, :] = f * (1 - prob)
        g[..., h:, :] = f * prob
        for j in range(5):
            a = np.moveaxis(f, 4 - j, 0)[0]
            b = np.moveaxis(g, 4 - j, 0)
            for k in range(4):
                lo = (k // 2) * h
                b[1 + k % 2, ..., lo : lo + h, :] += a * p[i * 5 + j, k]
        f = g
    # Only CTs left unmatched can draw their residual risk.
    for j in range(5):
        free, alive, dead = np.moveaxis(f, j, 0)
        prob = unpaired[:, 9 - j]
        f = np.stack([alive + free * (1 - prob), dead + free * prob], axis=j)
    out = f.reshape(1024, width).T
    return out / out.sum(1, keepdims=True)


def independent(p):
    v = np.ones((len(p), 1))
    for w in p.T:
        v = np.c_[v * (1 - w[:, None]), v * w[:, None]]
    return v


def margin(prob, q, alone):
    grid = prob.reshape(-1, 5, 5)
    used = np.c_[grid.sum(2), grid.sum(1)]
    t = (prob * q[:, :, [2, 3]].sum(2)).reshape(-1, 5, 5).sum(2)
    c = (prob * q[:, :, [1, 3]].sum(2)).reshape(-1, 5, 5).sum(1)
    assert used.max() < 1 + 1e-8
    return np.c_[t, c] + alone * (1 - used), np.c_[t, c]


def build(split):
    with np.load(assign(split)) as f:
        r = f["r"]
        odds = np.exp(f["score"]) * f["valid"]
        prob = f["prob"]
    with np.load(rest(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        single = f["rest"]
        live = f["live"]
        peer = f["peer"]
        direct = f["direct"]
    out = {}
    with np.load(kills(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        for k in ["shared", "flip", "wrong", "timed"]:
            q = f[k] @ np.eye(4)[LABEL["all"]]
            out[k] = counts(odds, q, prob)
            out[k + "_risk"] = margin(prob, q, single)[0]
            print(split, k, flush=True)
        without = counts(odds, f["timed"] @ np.eye(4)[LABEL["without"]], prob)
    out["without"] = without
    out["prior"] = load_law(split, r)["terminal"]
    out["peer_risk"] = margin(prob, q, peer)[0]
    out["direct_risk"] = direct
    out["matched_risk"] = margin(prob, q, single)[1]
    law = np.empty((len(r), 1024))
    for i in range(0, len(r), 256):
        m = slice(i, i + 256)
        law[m] = masklaw(odds[m], q[m], single[m])
        if i % 5120 == 0:
            check = masklaw(odds[m], q[m], np.zeros_like(single[m]))
            np.testing.assert_allclose(check @ np.eye(36)[CELL], out["timed"][m].reshape(-1, 36), atol=1e-10)
    np.testing.assert_allclose(law @ MASK, out["timed_risk"], atol=1e-9)
    assert (out["timed_risk"][~live] == 0).all()
    np.testing.assert_allclose(law.sum(1), 1)
    np.save(actors(split), law)
    for k, p in [("chain", law), ("factor", independent(out["timed_risk"])), ("direct", independent(direct))]:
        out[k] = (p @ np.eye(36)[CELL]).reshape(-1, 6, 6)
    np.savez(path(split), r=r, **out)


def score():
    d = development()[0]
    t = targets()
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as v:
            f = dict(v)
        r = f["r"]
        idx = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][idx], r)
        y = t["dead"][idx] <= 320
        mask = y @ (2 ** np.arange(10))
        a, b = state(t["y"][idx], t["end"][idx], "all")
        fr = d.iloc[r]
        w = np.ones(len(r)) / len(r)

        def loss(p, ix):
            p = p.reshape(len(ix), -1)
            return 1 + (p * p).sum(1) - 2 * p[np.arange(len(p)), ix]

        full = np.load(actors(s), mmap_mode="r")
        for task, results, key in [
            ("matched", {k: loss(f[k], 6 * a + b) for k in ("timed", "shared", "wrong", "flip", "prior")}, "timed"),
            ("counts", {k: loss(f[k], CELL[mask]) for k in ("chain", "factor", "direct")}, "chain"),
            (
                "actors",
                dict(
                    chain=loss(full, mask),
                    direct=loss(independent(f["direct_risk"]), mask),
                    factor=loss(independent(f["timed_risk"]), mask),
                ),
                "chain",
            ),
            ("individual", {k: ((v - y) ** 2).sum(1) for k, v in f.items() if k.endswith("_risk")}, "timed_risk"),
        ]:
            for ref, old in results.items():
                if ref == key:
                    continue
                new = results[key]
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(r),
                        base=w @ old,
                        score=w @ new,
                        gain=w @ (old - new),
                        **compare(fr, old - new, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pulsemask.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        for s in [args.split] if args.split else SPLITS:
            build(s)
    if not args.split:
        score()
