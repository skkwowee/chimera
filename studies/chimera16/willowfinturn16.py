"""Willowfin. Freeze fitted Heading and alter routes only at inference.

The earlier Flip refit permits the model to relearn the permutation.
Here all three seeds reproduce Heading exactly before reversal, averaging
toward and away, or using a teammate's route opening. Retain original
training normalization. These are off-distribution stress tests.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import pandas as pd
import torch
from willowfinnav16 import (
    BANK,
    EARLY,
    FILE,
    SEEDS,
    START,
    align,
    development,
    extra,
    fit,
    inputs,
    labels,
    path,
    splits,
    tensor,
)
from willowfinscore16 import OUT, bootstrap, first, late, outside


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    d = development()[0]
    split = splits(d, t, "strict")
    x, e, z, live, op = inputs(align(t), u, u["info"], "branch")

    def cat(k):
        return torch.cat([e, extra(t, b, k)], -1)

    a = cat("heading")
    flip = cat("flip")
    swap = cat("swap")
    swap[..., [-11, -1]] = 0
    args = x, a, z, live, op
    target = labels(t, b, h)
    prior = tensor(u["strict"])
    stress = (flip, (a + flip) / 2, swap)
    pred = (
        torch.stack([fit(args, target, prior, split, "branch", s, perturb=stress) for s in SEEDS]).mean(0).cpu().numpy()
    )
    with np.load(path("heading")) as f:
        np.testing.assert_array_equal(pred[0], f["pred"])
    truth = np.where(b["lag"] >= 64, b["role"], 10)
    p = late(pred[:, :, :-1].reshape(4, len(truth), 10, 54)[..., :21].astype(float))
    y = np.eye(11)[truth]
    loss = ((p - y) ** 2).sum(-1)
    m = outside(t)
    risks = (loss * m).sum(2) / m.sum(1)
    r = t["r"]
    ix = np.arange(len(r))
    rows = []
    for scope, j in dict(all=ix, first=first(r, t["clock"], -ix)).items():
        stat = bootstrap(d, r[j])
        for ref, v in zip(("flip", "mean", "swap"), risks[1:], strict=True):
            rows.append(
                dict(
                    scope=scope,
                    ref=ref,
                    n=len(j),
                    score=risks[0, j].mean(),
                    base=v[j].mean(),
                    **stat(v[j] - risks[0, j]),
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "willowfinturn.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
