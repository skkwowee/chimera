"""Name the survivor in opening exchanges holding direction probabilities fixed."""

import numpy as np
import pandas as pd
from worldrelayduel16 import OUT, choose, damage, design, inputs


def targets(d, slots, code, lead, trade):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    truth = np.zeros((len(d), 4))
    for h in np.flatnonzero(code < 2):
        row = d.iloc[h]
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        at = (tick == row.tick + lead[h]) & (gun == 1)
        hurt = at & (kind == 0) & (hp > 0)
        incoming = at & (kind == 1) if trade else hurt
        names = b[hurt & (a == row.k)] if code[h] == 0 else a[incoming & (b == row.k)]
        sel = np.isin(slots[h], names)
        assert sel.any()
        truth[h] = sel / sel.sum()
    return truth


def features(d, x, slots, clear, angle):
    t = np.arange(len(d))[:, None]
    k = d.k.to_numpy()[:, None]
    v = d.v.to_numpy()[:, None]

    def proximity(slot):
        return np.exp(-np.linalg.norm(x[t, slots, :3] - x[t, slot, :3], axis=2) / 600)

    a = np.exp(-angle[t, k, slots] / 16)
    b = np.exp(-angle[t, slots, k] / 16)
    u = clear[t, k, slots]
    w = clear[t, slots, k]
    me = x[t, slots]
    return np.stack(
        [
            proximity(k),
            proximity(v),
            a,
            b,
            u,
            w,
            a * u,
            b * w,
            a * b * u * w,
            me[:, :, 5] / 100,
            me[:, :, 8] > 0,
            me[:, :, 9],
            me[:, :, 10],
            me[:, :, 14] > 0.1,
        ],
        axis=2,
    )


def run(history=None):
    d, x, m, clear, angle = inputs()
    n = len(d)
    t = np.arange(n)
    assert (m.sum(1) == 4).all()
    slots = np.where(m)[1].reshape(n, 4)
    z, masks = design(d, x, m, clear, angle)
    feat = features(d, x, slots, clear, angle)
    blocks = np.arange(feat.shape[2])[None, :] < np.array([2, 9, 14])[:, None]
    if history is not None:
        feat, blocks, names = history(d, x, slots, feat)
    give, take = damage(d)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for endpoint, code, lead in [
        ("trade", np.select([d.label == "follow", d.label == "trade"], [0, 1], 2), d.lead.to_numpy()),
        ("damage", np.select([give < take, take < give], [0, 1], 2), np.minimum(give, take)),
    ]:
        who = targets(d, slots, code, lead, endpoint == "trade")
        unique = who.max(1) == 1
        truth = np.c_[who * (code == 0)[:, None], who * (code == 1)[:, None], code == 2]
        np.testing.assert_allclose(truth.sum(1), 1)
        for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
            splits = []
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    held = set(teams[te].explode())
                    tr &= teams.map(held.isdisjoint).to_numpy()
                    assert held.isdisjoint(teams[tr].explode())
                assert not np.isin(s[tr], s[te]).any() and all((code[tr] == j).any() for j in [0, 1])
                splits.append((tr, te))
            gate = choose(z, np.ones((n, 3), bool), np.ones(n, bool), np.eye(3)[code], np.ones(n), splits, masks[2:3])[
                0
            ]
            choice = np.stack(
                [choose(feat, np.ones((n, 4), bool), code == j, who, np.ones(n), splits, blocks) for j in [0, 1]],
                axis=2,
            )
            nearest = np.repeat(np.eye(4)[feat[:, :, 0].argmax(1)][:, None, :], 2, axis=1)
            variants = [
                ("aim", choice[1]),
                ("spacing", choice[0]),
                ("state", choice[2]),
                ("uniform", np.full_like(choice[1], 0.25)),
                ("nearest", nearest),
                ("rotated", np.roll(choice[1], 1, axis=2)),
            ]
            if history is not None:
                variants = list(zip(names, choice, strict=True))
            for name, q in variants:
                prob = q * gate[:, :2, None]
                np.testing.assert_allclose(prob.sum(2), gate[:, :2], atol=1e-6)
                pred = np.c_[prob.reshape(n, 8), gate[:, 2]]
                loss = ((truth - pred) ** 2).sum(1)
                if name == variants[0][0]:
                    ref = loss
                diff = loss - ref
                lo, hi = np.quantile(boot(diff) / boot(np.ones(n)), [0.025, 0.975])
                conditional = q[t, code.clip(max=1)]
                correct = unique & (conditional.argmax(1) == who.argmax(1))
                call = pred[:, :8].max(1) >= 0.25
                right = call & (truth[t, pred[:, :8].argmax(1)] == 1)
                rows.append(
                    dict(
                        task=endpoint,
                        split=split,
                        model=name,
                        n=n,
                        unique=unique.sum(),
                        ambiguous=sum((code < 2) & ~unique),
                        give=sum(correct & (code == 0)) if name != "uniform" else np.nan,
                        take=sum(correct & (code == 1)) if name != "uniform" else np.nan,
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        expected=pred[call, :8].max(1).sum(),
                        hits=right.sum(),
                        late=sum(right & (lead >= 16)),
                        false20=20 * sum(call & ~right) / n,
                        lead=np.median(lead[right]) if right.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out[out.split == "series"].to_string(index=False))
    file = "worldrelayactor16_scores.csv" if history is None else "worldrelaytrace16_scores.csv"
    out.to_csv(OUT / file, index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
