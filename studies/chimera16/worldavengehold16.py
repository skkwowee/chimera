"""Cross hit direction with timing and isolate changes in facing on recent pairs. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengehittime16 import OUT, compare, hits, run, wrapper


def check(
    rows,
    split,
    meta,
    g,
    use,
    mat,
    real,
    wrong,
    features,
    model,
    stock_only,
    *,
    tick,
    current,
    u,
    s,
    v,
    sign,
    total,
    cache,
):
    now, rows_idx, src, dst, _, _, _, old, new = cache["inputs"]
    for actual, expected in [(u, rows_idx), (s, src), (v, dst)]:
        np.testing.assert_array_equal(actual, expected)
    outgoing, incoming = hits(tick, u, s, v)
    pre, post = outgoing.T > 0
    revpre, revpost = incoming.T > 0
    np.testing.assert_allclose(outgoing.sum(1), mat[:, 13:15].sum(1))
    cue = mat[:, 10]
    prior = old["flash"][:, 1]

    def facing(angles):
        gap = now[u, v, :3] - now[u, s, :3]
        gap[:, 2] -= 19
        yaw, pitch = np.deg2rad(angles[u, s, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        dot = (gap * view).sum(1) / np.linalg.norm(gap, axis=1).clip(1)
        return np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 15) * mat[:, 9]

    np.testing.assert_allclose(facing(now), cue, atol=1e-6)
    fixed = facing(current)

    def compact(a):
        return features(a, real)[:, [0, 1, 2, 3, 6]]

    x = compact(cue)
    lost = current[u, v, 5].astype(float) / 100 - real[:, 0]
    mult = np.bincount(10 * u + v)[10 * u + v]
    controls = np.c_[
        total(sign * lost / mult),
        total(sign * (lost > 0) / mult),
        total(sign * outgoing[:, 0]),
        total(sign * outgoing[:, 1]),
    ]
    transition = np.c_[np.minimum(fixed, cue), np.maximum(cue - fixed, 0), np.maximum(fixed - cue, 0)]

    def history(sel):
        return np.column_stack([total(sign * sel * col) for col in transition.T])

    alternatives = dict(
        noPre=pre,
        noPost=post,
        noRevPre=revpre,
        noRevPost=revpost,
        noPreOnly=pre & ~post,
        noPostOnly=post & ~pre,
        noBoth=pre & post,
    )
    for strength in [10, 30, 90]:

        def score(a, pen=strength):
            return model(a, pen)(a)

        scores = {name: score(compact(cue * ~mask)) for name, mask in alternatives.items()}
        scores.update(
            aligned=score(x),
            stock=stock_only,
            postOnly=score(compact(cue * post)),
            stale=score(compact(np.where(post, prior, cue))),
            fixed=score(compact(np.where(post, fixed, cue))),
            retarget=score(compact(np.where(post, np.minimum(cue, fixed), cue))),
            controlled=score(np.c_[controls, x]),
            history=score(np.c_[controls, x, history(post)]),
            earlier=score(np.c_[controls, x, history(pre)]),
            reverse=score(np.c_[controls, x, history(revpost)]),
        )
        tests = [("aligned", key) for key in [*alternatives, "stock", "postOnly", "stale", "fixed", "retarget"]] + [
            (key, "controlled") for key in ["history", "earlier", "reverse"]
        ]
        for name, sel in [("all", use), ("post", use & (total(post) > 0))]:
            compare(rows, meta, g, sel, 16, f"{name}{strength}", split, scores, tests, ["winner"])
    print(
        split,
        "distinct observations with pre-only, post-only or repeated directed edges",
        *[sum(use & (total(a) > 0)) for a in [pre & ~post, post & ~pre, pre & post]],
        flush=True,
    )


if __name__ == "__main__":
    rows = []
    cache = {}
    run(partial(wrapper, cache=cache, rows=rows, check=partial(check, cache=cache)), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengehold16_scores.csv", index=False, float_format="%.10f")
