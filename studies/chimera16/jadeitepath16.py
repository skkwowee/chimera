"""Jadeite. Score subsequent estimated sight and damage jointly.

One row per directed live pair. First takes the lowest local pair
at the first qualifying reading per round. Compare the learned joint
to the product of its own marginal estimates. Development only.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import reverse, side
from jadeitepress16 import sampled
from jadeitescore16 import OUT, assess_one, bank, development, loadkit, models, read
from jadeitewindow16 import BITS, FILE, labels


def sample(z):
    use, sight, code, level, t, kill = labels(z)
    m = (z["dt"] == 16) & use
    b = bank(z)
    current = sight[m, ..., 0]
    v = sampled(z, b, loadkit(z))[m]
    gate = v[..., 0] > 0
    line = (v[..., 3] >= np.exp(-45 / 12)) & reverse(side(b["base"], 11, 37) == 0)[m, ..., None]
    np.testing.assert_array_equal(line[..., 0], current)
    h = b["possible"][m]
    live = np.concatenate([h, h.transpose(0, 2, 1)], 1)
    select = dict(
        live=live,
        open=current,
        closed=live & ~current,
        emerge=~current & line.any(3),
        hold=line.all(3),
        breaks=current & ~line.all(3),
        armed=gate.all(3),
        multiple=gate[..., 0] & (gate[..., 0].sum(2, keepdims=True) >= 2),
    )
    y = np.eye(32, dtype="f")[code[m] * 4 + level[m]]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["use"], use[z["dt"] == 16])
    return m, y, select, t[m], kill[m], sight[m]


def terms(q):
    p = q.reshape(*q.shape[:-1], 8, 4)
    a = p.sum(-1)
    b = p.sum(-2)
    return dict(
        joint=q,
        pattern=a,
        fate=b,
        soon=a @ BITS[:, 0],
        late=a @ BITS[:, 2],
        allthree=a[..., 7],
        any=1 - a[..., 0],
        damage=1 - b[..., 0],
        death=b[..., 2] + b[..., 3],
        traded=b[..., 3],
        blind=p[..., 0, 1:].sum(-1),
        both=p[..., 1:, 1:].sum((-2, -1)),
    )


def apart(q):
    p = q.reshape(*q.shape[:-1], 8, 4)
    return (p.sum(-1, keepdims=True) * p.sum(-2, keepdims=True)).reshape(q.shape)


def main():
    z = read()
    m, y, mask, _, _, _ = sample(z)
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    rows = []
    for tag, h in mask.items():
        a = terms(y[h])
        print(tag, h.sum(), {k: round(v.sum()) for k, v in a.items() if v.ndim == 1}, flush=True)
    for s in ("strict", "teams", "maps"):
        raw = models(FILE, z, z["dt"] == 16, s)
        for tag, h in mask.items():
            if s != "strict" and tag not in ("live", "open", "emerge"):
                continue
            i = np.where(h)[0]
            here = dict(r=z["r"][m][i])
            frame = fr.iloc[i].reset_index(drop=True)
            a = terms(y[h])
            p = {k: terms(v[h]) for k, v in raw.items()}
            p["product"] = terms(apart(raw["chain"][h]))
            for task, actual in a.items():
                if tag not in ("live", "open", "emerge") and task not in ("damage", "pattern", "death", "both"):
                    continue
                arm = {k: v[task] for k, v in p.items()}
                assess_one(rows, here, frame, s, np.ones(len(i), bool), tag, task, actual, arm, "chain")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "jadeitepath.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
