"""Forecast the reference killer's loss of exposure to frozen observers. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldproject16 import project
from worldreadiness16 import main as run
from worldturngate16 import read


def main():
    rows = []
    calls = []

    def disengage(d, r, t, old, now, u, s, v, aim, active, access, opener, idx, variants, fire, recent, trade, lead):
        n = len(r)
        ix = np.arange(n)
        player = idx[ix, opener]
        assert (player >= 0).all()
        ref = v == opener[u]
        a = u[ref]
        b = s[ref]
        c = v[ref]

        def group(z):
            return np.bincount(a, z, minlength=n)

        # Observer position, flash and smoke are frozen at tick 16.
        future = read(d, t, 3)
        actual = now.copy()
        actual[ix, opener] = future[ix, opener]
        rays = project(d, r, old, now, actual, a, b, c, separate=True)
        seen = access[ref]
        exposed = group(seen) > 0
        alive = future[ix, opener, 5] > 0
        lost = (group(seen & rays[:, 4]) == 0) & alive
        fired = fire[player]
        burst = recent[player] < 16
        # Unavailable future poses, death or round end are a separate outcome.
        state = np.where(alive, 1 + lost.astype(int) + 2 * fired, 0)
        target = np.eye(5)[state]
        peer = rotate(old[:, :, 5] > 0)
        previous = old.copy()
        step = now[:, :, :3] - old[:, :, :3]
        previous[ix, opener, :3] = now[ix, opener, :3] - step[ix, peer[ix, opener]]
        swapped = project(d, r, previous, now, now, a, b, c, separate=True)[:, 6]

        def derive(clear):
            return np.c_[group(seen & clear) == 0, group(seen & clear), group(seen * clear * aim[ref])]

        base = np.c_[variants["both"][player], group(seen), group(seen * aim[ref])]
        models = {
            "base": base,
            "self": np.c_[base, derive(rays[:, 6])],
            "peer": np.c_[base, derive(swapped)],
            "enemy": np.c_[base, derive(rays[:, 5])],
            "both": np.c_[base, derive(rays[:, 1])],
        }
        future_wall = project(d, r, old, now, future, a, b, c)[:, 4]
        observer_live = future[a, b, 5] > 0
        dynamic = alive & (group(seen & observer_live) > 0) & (group(seen & observer_live & future_wall) == 0)

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target_set,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            test = use & exposed
            assert not (test & (lead > 0) & (lead <= 32) & alive).any()
            weights = w * exposed
            losses = {}
            risk0 = group(p[ref])
            for name, x in models.items():
                # Factor survival, firing and loss of exposure.
                def binary(label, mask, x=x):
                    beta = fit(x, label, ix, weights * mask, True, pen=32)[fold]
                    return expit((x * beta).sum(1))

                death = binary(~alive, np.ones(n))
                shoot = binary(fired, alive)
                hold = binary(lost, alive & ~fired)
                moving = binary(lost, alive & fired)
                q = np.c_[
                    death,
                    (1 - death) * (1 - shoot) * (1 - hold),
                    (1 - death) * (1 - shoot) * hold,
                    (1 - death) * shoot * (1 - moving),
                    (1 - death) * shoot * moving,
                ]
                np.testing.assert_allclose(q.sum(1), 1)
                direct = binary(trade, np.ones(n))
                aug = np.c_[x, target[:, [0, 2, 3, 4]]]
                beta = fit(aug, trade, ix, weights, True, pen=32)[fold]
                raw = (x * beta[:, :-4]).sum(1)
                value = expit(raw[:, None] + beta[:, -4:] @ np.eye(5)[[0, 2, 3, 4]])
                mix = (q * value).sum(1)
                updated = binary(dynamic, np.ones(n))
                losses[name] = np.c_[
                    (updated - dynamic) ** 2,
                    ((q - target) ** 2).sum(1),
                    (q[:, 2] + q[:, 4] - lost) ** 2,
                    (q[:, 2] - target[:, 2]) ** 2,
                    (q[:, 3] + q[:, 4] - alive * fired) ** 2,
                    (direct - trade) ** 2,
                    (mix - trade) ** 2,
                ]
                for kind, risk in [("direct", direct), ("mix", mix), ("first", risk0)]:
                    for cutoff in [0.2, 0.35, 0.5]:
                        flag = test & (risk >= cutoff)
                        good = flag & (trade > 0)
                        times = (lead[good] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                head=kind,
                                threshold=cutoff,
                                reads=test.sum(),
                                absent=(test & ~alive).sum(),
                                dynamic=(test & dynamic).sum(),
                                common=(test & lost & dynamic).sum(),
                                dynamic_trades=(test & dynamic & (trade > 0)).sum(),
                                lost=(test & lost).sum(),
                                retained=(test & alive & ~lost).sum(),
                                lost_trades=(test & lost & (trade > 0)).sum(),
                                retained_trades=(test & alive & ~lost & (trade > 0)).sum(),
                                burst=(test & burst).sum(),
                                ceased=(test & burst & alive & ~fired).sum(),
                                both=(test & burst & lost & ~fired).sum(),
                                events=trade[test].sum(),
                                calls=flag.sum(),
                                hits=good.sum(),
                                errors=(flag & ~good).sum(),
                                expected=risk[flag].sum(),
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
                "exposed",
                split,
                losses,
                [("self", k) for k in ["base", "peer", "enemy", "both"]],
                ["dynamic", "state", "lost", "quiet_loss", "firing", "direct", "mix"],
            )
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "trade",
                split,
                {
                    "mix": losses["self"][:, 6:],
                    "direct": losses["self"][:, 5:6],
                    "first": ((risk0 - trade) ** 2)[:, None],
                },
                [("mix", "direct"), ("mix", "first")],
                ["trade"],
            )
            print(split, test.sum(), flush=True)

        return score

    run(disengage=disengage)
    pd.DataFrame(rows).to_csv(OUT / "worldbreak16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldbreak16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
