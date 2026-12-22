"""Wavellite. Isolating the probability of a local encounter.

Primary strict three-way summed Brier averaged over live matchups
then equally over pauses. No exclusion for activity, interruption,
end of round or lack of contact. Direction swaps hold each matchup
probability fixed. Conditional direction and largest-score hits are
retrospective diagnostics only. Check the sum of each survivor's
mutually exclusive encounter probabilities. Free and Direct allow
incoherent sums. Report excess explicitly. Fixed predictions in
whole-series bootstrap intervals. Development only.
"""

import numpy as np
import pandas as pd
from rubyscore16 import bootstrap, development, first
from unakitescore16 import contacts
from variscitegate16 import path as gate
from variscitescore16 import REV
from variscitescore16 import read as earlier
from wavellitenet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key):
    with np.load(path(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    return i, p[:, :1125].reshape(-1, 25, 45), p[:, -1]


def event(q):
    return q[:, :, :42].reshape(-1, 25, 3, 2, 7)


def mean(score, valid):
    return (score * valid).sum(1) / valid.sum(1).clip(min=1)


def cat(p, y):
    q = np.concatenate([p, 1 - p.sum(-1, keepdims=True)], -1)
    return 1 + (q * q).sum(-1) - 2 * np.take_along_axis(q, y[..., None], axis=-1)[..., 0]


def rate(t, i, clean, anchor):
    phase = t["phase"][i]
    side = t["side"][i]
    valid = t["valid"][i]
    label = np.where(phase == 2, side, 2)
    mass = clean.sum(-1, keepdims=True)
    fixed = anchor.sum(-1, keepdims=True)
    direction = clean / mass.clip(1.0e-20)
    same = anchor / fixed.clip(1.0e-20)
    now = phase == 2
    dest = clean.reshape(len(i), 50).argmax(1)
    pick = mass[:, :, 0].argmax(1)
    best = np.arange(len(i))
    return dict(
        clean=mean(cat(clean, label), valid),
        encounter=mean((mass[:, :, 0] - now) ** 2, valid),
        direction=mean(cat(fixed * direction, label), valid),
        assignment=mean(cat(mass * same, label), valid),
        conditional=mean((direction[:, :, 0] - (side == 0)) ** 2, now),
        rank=(label[best, dest // 2] != dest % 2).astype(float),
        rank_pair=(~now[best, pick]).astype(float),
    )


def score(z, t, i, p, w, anchor):
    phase = t["phase"][i]
    side = t["side"][i]
    fate = t["end"][i]
    valid = t["valid"][i]
    a = event(p)
    q = a.sum(-1).astype(float)
    clean = q[:, :, 2]
    out = rate(t, i, clean, anchor)

    def directed(prob, ok):
        return mean(cat(prob, np.where(ok, side, 2)), valid)

    match = q.sum((2, 3)) * valid
    c = match.reshape(len(i), 5, 5)
    maximum = np.maximum(c.sum(1).max(1), c.sum(2).max(1))
    out.update(
        early=directed(q[:, :, 0], phase == 0),
        active=directed(q[:, :, 1], phase == 1),
        all=directed(q.sum(2), phase < 3),
        time=mean(cat(q.sum(3), np.minimum(phase, 3)), valid),
        full=mean(cat(p[:, :, :44], t["code"][i]), valid),
        rival=mean(cat(p[:, :, 42:44], np.where((phase == 3) | (phase == 4), phase - 3, 2)), valid),
        safe=directed(a[:, :, 2, :, 4], (phase == 2) & (fate == 4)),
        finish=directed(a[:, :, 2, :, 4:].sum(-1), (phase == 2) & (fate >= 4)),
        convert=directed(a[:, :, :, :, 2:].sum((2, 4)), (phase < 3) & (fate >= 2)),
        traded=directed(a[:, :, :, :, 6].sum(2), fate == 6),
        excess=(maximum > 1.00001).astype(float),
        win=(w - z["frame"].win.to_numpy(float)[i]) ** 2,
    )
    return out


def panels(z, t, i, recent):
    g = np.arange(len(i))
    name = (t["phase"][i] == 2).any(1)
    num = z["live"][i].reshape(-1, 2, 5).sum(2)
    quiet = ~(recent[i] & z["live"][i] & (np.arange(10) != z["i"][i, None])).any(1)
    return dict(
        all=g,
        first=first(z["r"][i], z["tick"][i], -g),
        crowd=g[num.min(1) >= 3],
        quiet=g[quiet],
        post=g[z["plant"][i].astype(bool)],
        named=g[name],
    )


def main():
    d = development()[0]
    z, _ = load()
    t = targets(z)
    recent, _ = contacts(z)
    rows = []
    for s in SPLITS:
        i, p, _ = read(z, s, "contest")
        anchor = event(p)[:, :, 2].sum(3).astype(float)
        pool = {}
        for key in MAIN + (TEST if s == "strict" else ()):
            i, q, w = read(z, s, key)
            pool[key] = score(z, t, i, q, w, anchor)
            if key not in ("direct", "free"):
                assert not pool[key]["excess"].any()
        j, q, _ = earlier(z, s, "gate", gate)
        np.testing.assert_array_equal(i, j)
        global_pair = q[:, 2].sum(-1)
        marginal = np.stack([global_pair[:, :25], global_pair[:, REV[:25]]], 2)
        pool["global"] = rate(t, i, marginal, anchor)
        for scope, g in panels(z, t, i, recent).items():
            stat = bootstrap(d, z["r"][i[g]])
            for ref, data in pool.items():
                if ref == "contest":
                    continue
                for task, err in data.items():
                    if (scope == "named") != (task in ("conditional", "rank", "rank_pair")):
                        continue
                    if scope not in ("all", "named") and task not in ("clean", "rival", "win"):
                        continue
                    a = err[g]
                    b = pool["contest"][task][g]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=ref,
                            model="contest",
                            n=len(g),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "wavellitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='clean'").to_string(index=False))


if __name__ == "__main__":
    main()
