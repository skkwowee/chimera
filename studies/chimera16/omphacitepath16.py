"""Omphacite. Measure early firing, settling and later pair outcomes.

All groups are set before the phase. Emerging includes cases
where the velocity projection predicts an unflashed line at
either +8 or +24. Fast and Slow use the previous eight ticks,
not the action label. Shot is unconditional by the shooter
within 16 ticks, including at another target. Damage refers only
to the named target after tick 16. Score the full path and
marginal events per directed pair. For the matched comparison
hold Sequence's marginals fixed but break their association.
Development spectator study.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import reverse, side
from jadeitepath16 import apart
from jadeitepress16 import sampled
from jadeitescore16 import OUT, assess_one, bank, development, loadkit, models, read
from omphacitephase16 import FILE, labels


def sample(z):
    use, sight, code, level, t, kill = labels(z)
    m = (z["dt"] == 16) & use
    b = bank(z)
    current = sight[m, ..., 0]
    v = sampled(z, b, loadkit(z))[m]
    gate = v[..., 0] > 0
    line = (v[..., 3] >= np.exp(-45 / 12)) & reverse(side(b["base"], 11, 37) == 0)[m, ..., None]
    np.testing.assert_array_equal(line[..., 0], current)
    fast = reverse(side(b["base"], 13, 39))[m] > 0.24
    fired = reverse(side(b["base"], 17, 43))[m] > 0.26
    h = b["possible"][m]
    live = np.concatenate([h, h.transpose(0, 2, 1)], 1)
    select = dict(
        live=live,
        open=current,
        closed=live & ~current,
        emerge=~current & line.any(3),
        hold=line.all(3),
        breaks=current & ~line.all(3),
        fast=fast & current,
        slow=~fast & current,
        fast_new=fast & ~fired & current,
        fast_busy=fast & fired & current,
        multiple=gate[..., 0] & (gate[..., 0].sum(2, keepdims=True) >= 2),
    )
    y = np.eye(32, dtype="f")[code[m] * 4 + level[m]]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["use"], use[z["dt"] == 16])
    return m, y, select, t[m], kill[m], code[m]


def terms(q):
    p = q.reshape(*q.shape[:-1], 8, 4)
    a = p.sum(-1)
    b = p.sum(-2)
    slow = p[..., [2, 6], :]
    return dict(
        joint=q,
        phase=a,
        fate=b,
        fire=a[..., 4:].sum(-1),
        open=a[..., [1, 2, 5, 6]].sum(-1),
        slow=slow.sum((-2, -1)),
        burst=a[..., 6],
        fast=a[..., [1, 5]].sum(-1),
        interrupted=a[..., [3, 7]].sum(-1),
        damage=b[..., 1:].sum(-1),
        death=b[..., 2:].sum(-1),
        traded=b[..., 3],
        safe=b[..., 2],
        setup=slow[..., 1:].sum((-2, -1)),
        finish=slow[..., 2:].sum((-2, -1)),
        follow=p[..., 6, 1:].sum(-1),
    )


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
            if s != "strict" and tag not in ("live", "open", "fast", "emerge"):
                continue
            i = np.where(h)[0]
            here = dict(r=z["r"][m][i])
            frame = fr.iloc[i].reset_index(drop=True)
            a = terms(y[h])
            p = {k: terms(v[h]) for k, v in raw.items()}
            p["product"] = terms(apart(raw["sequence"][h]))
            for task, actual in a.items():
                if tag not in ("live", "open", "fast", "emerge") and task not in (
                    "damage",
                    "slow",
                    "setup",
                    "death",
                    "joint",
                ):
                    continue
                arm = {k: v[task] for k, v in p.items()}
                assess_one(rows, here, frame, s, np.ones(len(i), bool), tag, task, actual, arm, "sequence")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "omphacitepath.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
