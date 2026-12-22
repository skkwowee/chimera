"""Chrysoberyl. Isolate second-kill occurrence from pair identity.

Primary mechanistic comparison uses Cassiterite Chain's second-event
probability for everyone and compares its 51-way Brier against the
original direct pair probabilities normalized to that common rate.
Evaluate two hazards vs one separately. Secondary comparisons fix pair
probabilities and change only the clock, or select realized second
events and score normalized probabilities. All predictions are held
development, before the first gun kill. No realized rate at inference.
"""

import numpy as np
import pandas as pd
from cassiteritenext16 import event
from cassiteritenext16 import path as previous
from chrysoberylsplit16 import MAIN, TEST, path
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup


def conditional(p, b):
    rate = p.sum(1, keepdims=True)
    fallback = b["possible"] / b["possible"].sum(1, keepdims=True)
    return np.divide(p, rate, out=fallback, where=rate > 0)


def predictions(b, s):
    q = read(b, s, "chain", previous)
    out = dict(chain=q[..., 1], original=read(b, s, "direct", previous)[..., 10], head=q[..., 10])
    for k in MAIN + (TEST if s == "strict" else ()):
        p = read(b, s, k, path)
        out[k] = p[..., int(k in ("direct", "naming"))]
        if k == "two":
            out["aux"] = p[..., 1]
    return out


def main():
    _, b, u, fr, use = setup()
    y = event(b)["y"][..., 0]
    flag = y.any(1)
    seen = {key: ix & flag for key, ix in use.items()}
    rows = []
    for s in SPLIT:
        out = predictions(b, s)
        for model in ("chain", "two"):
            ref = out[model]
            norm = conditional(ref, b)

            def metrics(p, ref=ref, norm=norm):
                diff = p - y
                a, v, side = parts(diff)
                ident = conditional(p, b)
                held = ident * ref.sum(1, keepdims=True) - y
                fixed = norm * p.sum(1, keepdims=True) - y
                return dict(
                    second=brier(diff),
                    event=diff.sum(1) ** 2,
                    fixed_rate=brier(held),
                    fixed_identity=brier(fixed),
                    shooter=brier(a),
                    victim=brier(v),
                    side=brier(side),
                )

            def detail(p):
                v = conditional(p, b)
                hit = y[np.arange(len(y)), v.argmax(1)]
                return dict(conditional=brier(v - y), miss=(~hit).astype(float))

            which = ("one", "time", "direct", "aux", "chain") if model == "two" else tuple(out)
            for fn, mask in ((metrics, use), (detail, seen)):
                start = len(rows)
                record(rows, s, fr, mask, fn(ref), {k: fn(out[k]) for k in which if k != model})
                for r in rows[start:]:
                    r["model"] = model
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "chrysoberylscore.csv", index=False, float_format="%.10f")
    print(
        df.query("model=='chain' and scope=='first' and task=='fixed_rate' and ref=='original'").to_string(index=False)
    )


if __name__ == "__main__":
    main()
