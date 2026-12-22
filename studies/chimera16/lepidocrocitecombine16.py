"""Lepidocrocite. Include same-side effects at the team level.

Pick two disjoint teammate pairs per side by the independent
probability of first taking damage from the same opponent. Keep
their individual distributions fixed. Convolve two adjusted tables
and a singleton into the six-state side distribution. Reweight the
prior opponent model's 36 outcomes to match the new side totals.
This approximation preserves team-level odds ratios. It need not
reproduce both sets of pairwise tables simultaneously.

Pressure ignores source identity in pairing. Shift alters source
alignment in the overlap model itself. Constant has no covariate.
Evaluate all held development readings, then the first per round.
"""

import numpy as np
import pandas as pd
from lepidocrociteally16 import FILE as ALLY
from lepidocrociteally16 import MAIN, TEST, A, B
from lepidocrocitescore16 import (
    FILE,
    OUT,
    PRICE,
    TEMPO,
    TRANSITION,
    assess_one,
    combine,
    development,
    injury,
    label,
    match,
    order,
    projected,
    read,
    selected,
    team,
)


def choose(tempo, pressure=False):
    src = tempo[:, :, :15].reshape(-1, 5, 5, 3).sum(3)
    if pressure:
        src = src.sum(2, keepdims=True)
    score = (src[:, A] * src[:, B]).sum(2)
    row = np.arange(len(src))
    one = score.argmax(1)
    used = (np.arange(5) == A[one, None]) | (np.arange(5) == B[one, None])
    two = np.where(used[:, A] | used[:, B], -1, score).argmax(1)
    seq = np.stack([one, two], 1)
    used[row, A[two]] = True
    used[row, B[two]] = True
    assert (used.sum(1) == 4).all()
    return 5 * A[seq] + B[seq], (~used).argmax(1)


def side(a, choice, q):
    seq, last = choice
    v = a.reshape(-1, 5, 4)
    n = len(v)
    mat = np.zeros((n, 25, 3, 3))
    mat[:, 5 * A + B] = q[:, 160:].reshape(n, 10, 3, 3)
    pairs, _ = match(np.stack([v, v], 1), seq, mat)
    transition = np.einsum("iak,kbj->iabj", TRANSITION, TRANSITION).reshape(96, 6)
    out = np.eye(6)[np.zeros(n, int)]
    for j in range(2):
        out = (out[:, :, None] * pairs[:, j].reshape(n, 1, 16)).reshape(n, 96) @ transition
    single = v[np.arange(n), last]
    single /= single.sum(1, keepdims=True)
    out = np.einsum("ni,na,iaj->nj", out, single, TRANSITION, optimize=True)
    return out.reshape(-1, 2, 6)


def rake(context, total):
    p = context.copy().reshape(-1, 6, 6)
    for j in range(96):
        p *= (total[:, 0] / p.sum(2).clip(1e-30))[:, :, None]
        p *= (total[:, 1] / p.sum(1).clip(1e-30))[:, None, :]
        if j in (7, 15, 31, 63) and abs(p.sum(2) - total[:, 0]).max() < 1e-8:
            break
    np.testing.assert_allclose(p.sum(2), total[:, 0], atol=1e-7)
    np.testing.assert_allclose(p.sum(1), total[:, 1], atol=1e-7)
    return p.reshape(-1, 36)


def main():
    z = read()
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    ok = np.ones(m.sum(), bool)
    truth = team(np.eye(36)[idx[m]])
    rows = []
    for s in ("strict", "teams", "maps"):
        tempo = selected(TEMPO, z, s, m, ["tempo"])["tempo"]
        a, mutual, _, _ = projected(tempo)
        cross = selected(FILE, z, s, m, ["context"])["context"][:, 160:].reshape(-1, 25, 3, 3)
        context = combine(match(a, order(mutual), cross)[0])
        raw = selected(ALLY, z, s, m, MAIN + TEST)
        pairs = choose(tempo)
        prob = dict(context=context)
        for k, v in raw.items():
            np.testing.assert_allclose(v[:, :160], raw["common"][:, :160], atol=1e-6)
            prob[k] = rake(context, side(a, pairs, v))
        prob["pressure"] = rake(context, side(a, choose(tempo, True), raw["common"]))
        np.testing.assert_allclose(rake(context, side(a, pairs, np.zeros_like(raw["common"]))), context, atol=2e-6)
        old = selected(PRICE, z, s, m, ("rates", "ferberite", "state"))
        pred = {k: team(v) for k, v in prob.items()}
        win = {k: (v * old["rates"]).sum(1) for k, v in prob.items()}
        win.update(state=old["state"], ferberite=old["ferberite"])
        for task, b in truth.items():
            assess_one(rows, here, fr, s, ok, "all", task, b, {k: p[task] for k, p in pred.items()}, "common")
        assess_one(rows, here, fr, s, ok, "all", "win", z["win"][m], win, "common")
        print(s, {k: round(float(((v - truth["joint"]) ** 2).sum(1).mean()), 7) for k, v in prob.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "lepidocrocitecombine.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
