"""Hold forecast side counts fixed and compare names inside each cell.

Strict development folds only. Use strandcount's gun paths plus residual
casualties. For cells without extra deaths, the two sides' counts can
also reflect the original gun trajectories. The 1,024-state distribution
determines identity conditional on counts, and every possible cell is
integrated. No realized test counts are needed for the calculation.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from gapfresh16 import rotate
from history16 import OUT, development
from strandbalance16 import load
from strandfit16 import bank
from strandgrid16 import grid, targets
from weavebalance16 import shuffled
from weavefit16 import distribution, losses
from weavegrid16 import BITS, CELL

ASSIGN = np.eye(36)[CELL]


def setup():
    g = grid()
    fit = bank("strict")
    b = load("strict")
    with np.load(OUT / "strandcount-local.npz") as f:
        np.testing.assert_array_equal(f["r"], np.arange(len(g["live"])))
        np.testing.assert_array_equal(f["pre"], ~g["post"])
        counts = f["extended"].reshape(-1, 36)
        guide = f["grid"].reshape(-1, 36)
        direct = f["win_direct"]
    assert fit["use"].all() and b["use"].all()
    assert (counts >= -1e-8).all()
    counts = counts.clip(min=0)
    counts /= counts.sum(1, keepdims=True)
    return g, fit, b, counts, guide, direct


def calibrate(p, counts):
    mass = p @ ASSIGN
    assert not ((mass == 0) & (counts > 1e-6)).any()
    scale = np.divide(counts, mass, out=np.zeros_like(mass), where=mass > 0)
    q = p * scale[:, CELL]
    q /= q.sum(1, keepdims=True)
    np.testing.assert_allclose(q @ ASSIGN, counts, atol=2e-6)
    return q


def forecasts(g, fit, b, counts, u, all_controls=True):
    live = g["live"][u]
    edge = fit["terms"][u]
    raw = distribution(b["matched"][u], edge, live)
    plain = distribution(fit["plain"][u], None, live)
    merged = calibrate(raw, counts[u])
    out = dict(plain=plain, matched=raw, free=calibrate(plain, counts[u]), merged=merged)
    if all_controls:
        wrong = distribution(b["wrong"][u], shuffled(edge, live), live)
        swap = rotate(live)
        unary = b["matched"][u][np.arange(len(swap))[:, None], swap]
        shifted = distribution(unary, shuffled(edge, live), live)
        out.update(
            wrong=calibrate(wrong, counts[u]),
            shifted=calibrate(shifted, counts[u]),
            joint=calibrate(distribution(fit["joint"][u], edge, live), counts[u]),
            mix=0.5 * (raw + merged),
        )
    return out


def main():
    d = development()[0]
    g, fit, b, counts, guide, direct = setup()
    y = targets() > 0
    code = y @ BITS
    result = {}
    for start in range(0, len(d), 384):
        u = slice(start, start + 384)
        live = g["live"][u]
        score = forecasts(g, fit, b, counts, u)
        for key, p in score.items():
            v = losses(p, code[u], y[u], live, live)
            v["win"] = (((p @ ASSIGN) * guide[u]).sum(1) - d.win.to_numpy()[u]) ** 2
            result.setdefault(key, []).append(v)
    data = {
        k: {
            task: np.concatenate([v[task] for v in lst]).astype(float)
            for task in ["set", "player", "counts", "margin", "nll", "miss", "win"]
        }
        for k, lst in result.items()
    }
    data["direct"] = dict(win=(d.win.to_numpy() - direct) ** 2)
    rows = []
    tests = [
        ("plain", "matched"),
        ("matched", "merged"),
        ("free", "merged"),
        ("wrong", "merged"),
        ("shifted", "merged"),
        ("merged", "joint"),
        ("merged", "mix"),
        ("direct", "merged"),
    ]
    for ref, key in tests:
        for scope, mask in dict(
            all=code >= 0, cold=g["hidden"] & g["quiet"], exposed=~g["hidden"], pre=~g["post"], post=g["post"]
        ).items():
            if scope not in ("all", "cold") and ref not in ("free", "matched", "direct"):
                continue
            for task, old in data[ref].items():
                if (ref in ["free", "wrong", "shifted"] or key == "joint") and task in ("counts", "margin", "win"):
                    continue
                diff = (old - data[key][task])[mask]
                if abs(diff).max() < 1e-10:
                    continue
                stat = compare(d.iloc[mask], diff, np.ones(len(diff)) / len(diff))
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(diff),
                        base=old[mask].mean(),
                        score=data[key][task][mask].mean(),
                        gain=diff.mean(),
                        **stat,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "strandmerge.csv", index=False)
    print(
        table.query("scope=='all' and task in ['set','player','win']")[
            ["ref", "model", "task", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
