"""Kosmochlor. Score the path from early fire to later damage.

Earlier deaths take precedence when collapsing impossible
combinations under independence. Preserve impossible mass in
the 32-way score. Masks use the pause only. Development only.
"""

import numpy as np
import pandas as pd
from enstatitefan16 import local, reverse, side
from jadeitepath16 import apart
from kosmochlorphase16 import FILE, labels
from kosmochlorscore16 import OUT, assess_one, bank, development, models, read, support


def sample(z):
    m = z["dt"] == 16
    b = bank(z)
    p = b["possible"][m]
    live = np.concatenate([p, p.transpose(0, 2, 1)], 1)
    h = support(z, m)
    ready = h["ready"].any(3)
    risk = h["threat"]

    def field(a):
        return reverse(side(b["base"], a, a + 26))[m]

    aim = field(29)
    screen = (aim >= np.exp(-45 / 12)) & (field(11) == 0)
    killer = local(z)[m] == z["killer"][m, None]
    masks = dict(
        live=live,
        trade=live & killer[:, :, None],
        open=screen,
        threat=risk,
        covered=risk & ready,
        alone=risk & ~ready,
        pending=risk & ~ready & h["pending"].any(3),
        new=screen & (field(26) == 0),
        tight=screen & (aim >= np.exp(-5 / 12)),
        moving=screen & (field(13) > 0.24),
    )
    code, level, *_ = labels(z)
    return m, np.eye(32, dtype="f")[4 * code[m] + level[m]], masks


def terms(v):
    q = v.reshape(*v.shape[:-1], 8, 4)
    a = q.sum(-1)
    b = q.sum(-2)
    finish = q[..., :3, 2:].sum(-2) + a[..., 6:]
    early = a[..., 6:].sum(-1)
    return dict(
        joint=v,
        phase=a,
        late=b,
        early=early,
        later=b[..., 2:].sum(-1),
        death=finish.sum(-1),
        reply=finish[..., 1],
        safe=finish[..., 0],
        repeat=q[..., 2, 1:].sum(-1),
        convert=q[..., 2, 2:].sum(-1),
        recover=q[..., 1, 1:].sum(-1),
        broken=q[..., 3:, 1:].sum((-2, -1)),
    )


def main():
    z = read()
    m, y, mask = sample(z)
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    rows = []
    for tag, h in mask.items():
        a = terms(y[h])
        print(tag, h.sum(), {k: round(v.sum()) for k, v in a.items() if v.ndim == 1}, flush=True)
    for s in ("strict", "teams", "maps"):
        raw = models(FILE, z, z["dt"] == 16, s)
        for tag, h in mask.items():
            if s != "strict" and tag not in ("live", "open", "covered"):
                continue
            i = np.where(h)[0]
            here = dict(r=z["r"][m][i])
            frame = fr.iloc[i].reset_index(drop=True)
            a = terms(y[h])
            p = {k: terms(v[h]) for k, v in raw.items()}
            p["product"] = terms(apart(raw["support"][h]))
            for task, actual in a.items():
                if tag not in ("live", "open", "covered") and task not in ("reply", "convert", "death", "joint"):
                    continue
                arm = {k: v[task] for k, v in p.items()}
                assess_one(rows, here, frame, s, np.ones(len(i), bool), tag, task, actual, arm, "support")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "kosmochlorpath.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
