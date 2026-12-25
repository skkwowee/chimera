"""Follow one designated helper over a longer window. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldproject16 import project
from worldreadiness16 import main as run
from worldturngate16 import read


def main(duration=None, joint=None):
    rows = []
    calls = []

    def study(d, r, t, old, now, u, s, v, aim, active, access, opener, idx, variants, fire, recent, trade, lead):
        n = len(r)
        ix = np.arange(n)
        ref = v == opener[u]
        a, b, c = u[ref], s[ref], v[ref]

        def group(z):
            return np.bincount(a, z, minlength=n)

        seen = access[ref]
        future = read(d, t, 3)
        rays = project(d, r, old, now, future, a, b, c, separate=True)
        survived = (future[a, b, 5] > 0) & (future[a, c, 5] > 0)
        lost = (group(seen & survived) > 0) & (group(seen & survived & rays[:, 4]) == 0)
        helper = t["ally"]
        loc = np.full(n, -1)
        selected = b == helper[a]
        loc[a[selected]] = np.flatnonzero(selected)
        assert (loc >= 0).all()
        np.testing.assert_array_equal(a[loc], ix)
        with np.load(OUT / "estuaryrole-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            line = f["visible"][:, :, 1]
            aimed = f["aimed"][:, :, 1]
        blocked = ~line[:, 2]
        exposed = group(seen) > 0
        ticks = np.arange(24, 129, 8)

        def onset(z):
            return np.where(z[:, 3:17], ticks, 999).min(1)

        opened = onset(line)
        focused = onset(aimed)
        reopened = (line[:, 3:16] & ~line[:, 4:17]).any(1)
        again = (np.maximum.accumulate(line[:, 3:16], axis=1) & ~line[:, 3:16] & line[:, 4:17]).any(1)
        assert not (again & ~reopened).any()
        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            log = f["events"]
        damage = np.full(n, 999)
        later = np.full(n, 999)
        for k, key in enumerate(keys):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = log[lo:hi].T
            delta = stamp - t["tick"][k]
            ok = (
                (delta > 32)
                & (delta <= 128)
                & (dst == opener[k])
                & (src == helper[k])
                & (gun == 1)
                & (kind == 0)
                & (dmg > 0)
            )
            damage[k] = delta[ok].min(initial=999)
            later[k] = delta[ok & (delta > 48)].min(initial=999)
        y = damage <= 128
        stages = np.digitize(opened, [33, 65, 129])
        target = np.eye(4)[stages]
        h = idx[ix, helper]
        z = idx[ix, opener]
        focus = aim[ref]
        near = np.exp(-np.linalg.norm(now[a, b, :3] - now[a, c, :3], axis=1) / 650)
        base = np.c_[
            np.ones(n),
            near[loc],
            focus[loc],
            active[ref][loc],
            now[ix, helper, 5] / 100,
            now[ix, opener, 5] / 100,
            recent[h] < 16,
            recent[z] < 16,
            group(seen),
            group(seen * focus),
        ]

        def motion(k):
            m = rays[:, k] & active[ref]
            return np.c_[base, m[loc], m[loc] * focus[loc], group(m & seen)]

        designs = {
            "static": base,
            "both": motion(1),
            "peer": motion(3),
            "reverse": motion(2),
            "helper": motion(5),
            "killer": motion(6),
        }

        if joint is not None:
            return joint(line, aimed, blocked, later, designs, survived[loc], trade, fire[h], fire[z], helper, opener)
        if duration is not None:
            return duration(line, aimed, blocked, damage, later, designs)

        def score(split, meta, g, use, w, fold, *args):
            test = use & blocked
            assert not (test & seen[loc]).any()
            losses = {}
            for name, x in designs.items():

                def binary(label, mask, x=x):
                    co = fit(x, label, ix, w * (mask & blocked), True, pen=32)[fold]
                    return expit((x * co).sum(1))

                q = np.zeros_like(target)
                for k in range(3):
                    q[:, k] = (1 - q.sum(1)) * binary(stages == k, stages >= k)
                q[:, 3] = 1 - q.sum(1)
                assert q.min() >= -1e-8
                direct = binary(y, blocked)

                def integrate(labels, pr, x=x):
                    aug = np.c_[x, labels[:, :-1]]
                    coef = fit(aug, y, ix, w * blocked, True, pen=32)[fold]
                    raw = (x * coef[:, : x.shape[1]]).sum(1)
                    return (pr * expit(raw[:, None] + np.c_[coef[:, x.shape[1] :], np.zeros(n)])).sum(1)

                mix = integrate(target, q)
                snap = binary(line[:, 4], blocked)
                single = integrate(np.c_[line[:, 4], ~line[:, 4]], np.c_[snap, 1 - snap])
                losses[name] = np.c_[
                    ((target - q) ** 2).sum(1),
                    (q[:, 3] - target[:, 3]) ** 2,
                    (direct - y) ** 2,
                    (mix - y) ** 2,
                    (single - y) ** 2,
                ]
                for tag, pr in [("direct", direct), ("mix", mix), ("snapshot", single)]:
                    for threshold in [0.1, 0.2, 0.35]:
                        flag = test & (pr >= threshold)
                        ok = flag & y
                        times = (damage[ok] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                head=tag,
                                threshold=threshold,
                                reads=test.sum(),
                                exposed=(test & exposed).sum(),
                                loss=(test & lost).sum(),
                                delayed=(test & lost & (opened > 32) & (opened <= 128)).sum(),
                                snapshot=(test & line[:, 4]).sum(),
                                opened=(test & (opened <= 128)).sum(),
                                aimed=(test & (focused <= 128)).sum(),
                                again=(test & again).sum(),
                                events=(test & y).sum(),
                                prior_line=(test & y & (opened < damage)).sum(),
                                prior_snapshot=(test & y & line[:, 4]).sum(),
                                calls=flag.sum(),
                                expected=pr[flag].sum(),
                                hits=ok.sum(),
                                errors=(flag & ~ok).sum(),
                                median_s=np.median(times) if len(times) else np.nan,
                                half_s=(times >= 0.5).sum(),
                            )
                        )
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "helper",
                split,
                losses,
                [("both", k) for k in designs if k != "both"],
                ["stage", "open", "direct", "mix", "snapshot"],
            )
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "damage",
                split,
                {k: losses["both"][:, [l]] for k, l in [("mix", 3), ("direct", 2), ("snapshot", 4)]},
                [("mix", "direct"), ("mix", "snapshot")],
                ["damage"],
            )
            print(split, test.sum(), flush=True)

        return score

    run(disengage=study)
    if duration is not None or joint is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldreopen16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldreopen16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
