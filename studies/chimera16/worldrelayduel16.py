"""Opening kill races with matched incidence and directional controls. Development only."""

import numpy as np
import pandas as pd
from worldrelaytempo16 import OUT, inputs
from worldrelaywho16 import choose


def damage(d):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    labels = []
    for row in d.itertuples():
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick
        hit = (dt > 0) & (dt <= 32) & (kind == 0) & (hp > 0) & (gun == 1)

        def opponent(slot, row=row):
            return (slot >= 0) & (slot < 10) & (slot // 5 == row.v // 5) & (slot != row.v)

        give = dt[hit & (a == row.k) & opponent(b)].min(initial=999)
        take = dt[hit & (b == row.k) & opponent(a)].min(initial=999)
        labels.append((give, take))
    return np.array(labels).T


def design(d, x, m, clear, angle):
    n = len(d)
    t = np.arange(n)
    k = d.k.to_numpy()
    nearby = np.linalg.norm(x[:, :, :3] - x[t, k, None, :3], axis=2)
    other = np.where((np.arange(10) // 5 == k[:, None] // 5) & (np.arange(10) != k[:, None]), nearby, np.inf).argmin(1)
    assert (other != k).all() and (x[t, other, 5] > 0).all()

    def geo(slot):
        a = np.exp(-angle[t, slot, :] / 16)
        b = np.exp(-angle[t, :, slot] / 16)
        u = clear[t, slot, :]
        v = clear[t, :, slot]
        return np.column_stack([(f * m).max(1) for f in [a, b, u, v, a * u, b * v, a * b * u * v]])

    me = x[t, k]
    base = np.c_[
        np.full(n, 4),
        k < 5,
        me[:, 5] / 100,
        me[:, 7] / 6000,
        me[:, 8].clip(0, 40) / 40,
        me[:, 9:11],
        me[:, 14] > 0.1,
        d.shots.to_numpy() / 6,
    ]
    spacing = np.c_[
        (m * np.exp(-nearby / 600)).max(1),
        (m * np.exp(-np.linalg.norm(x[:, :, :3] - x[t, d.v.to_numpy(), None, :3], axis=2) / 600)).max(1),
    ]
    cadence = np.c_[d.cadence == "fast", np.exp(-d.gap / 8)]
    blocks = [base, spacing, geo(k), geo(other), cadence]
    masks = np.repeat(
        np.array([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 1, 1, 0, 1]]),
        [z.shape[1] for z in blocks],
        axis=1,
    )
    z = np.column_stack(blocks)
    assert np.isfinite(z).all()
    return (z[:, None, None, :] * np.eye(3)[None, :, :, None]).reshape(n, 3, -1), np.tile(masks, (1, 3))


def run():
    d, x, m, clear, angle = inputs()
    n = len(d)
    z, masks = design(d, x, m, clear, angle)
    give, take = damage(d)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    assert teams.map(len).eq(2).all()
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for endpoint, code, lead in [
        ("trade", np.select([d.label == "follow", d.label == "trade"], [0, 1], 2), d.lead.to_numpy()),
        ("damage", np.select([give < take, take < give], [0, 1], 2), np.minimum(give, take)),
    ]:
        y = np.eye(3)[code]
        event = code != 2
        for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
            splits = []
            fraction = np.zeros(n)
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    held = set(teams[te].explode())
                    tr &= teams.map(held.isdisjoint).to_numpy()
                    assert held.isdisjoint(teams[tr].explode())
                assert not np.isin(s[tr], s[te]).any()
                splits.append((tr, te))
                fraction[te] = (code[tr & event] == 0).mean()
            q = choose(z, np.ones_like(y, bool), np.ones(n, bool), y, np.ones(n), splits, masks)
            p = q[2, :, :2].sum(1)
            fixed = np.c_[p * fraction, p * (1 - fraction), q[2, :, 2]]
            preds = np.concatenate([q, fixed[None]])
            losses = ((preds - y) ** 2).sum(2)
            for name, pred, loss in zip(
                ["base", "spacing", "aim", "wrong", "cadence", "fixed_direction"], preds, losses, strict=True
            ):
                diff = loss - losses[2]
                lo, hi = np.quantile(boot(diff) / boot(np.ones(n)), [0.025, 0.975])
                direction = pred[:, 0] / pred[:, :2].sum(1)
                call = pred[:, :2].max(1) >= 0.25
                right = call & (pred[:, :2].argmax(1) == code)
                rows.append(
                    dict(
                        task=endpoint,
                        split=split,
                        model=name,
                        n=n,
                        give=sum(code == 0),
                        take=sum(code == 1),
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        conditional=((direction[event] - y[event, 0]) ** 2).mean(),
                        calls=call.sum(),
                        expected=pred[call, :2].max(1).sum(),
                        hits=right.sum(),
                        late=sum(right & (lead >= 16)),
                        false20=20 * sum(call & ~right) / n,
                        lead=np.median(lead[right]) if right.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out[out.split == "series"].to_string(index=False))
    out.to_csv(OUT / "worldrelayduel16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
