"""Score the next responder with and without revealing the first pair."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, weights
from replyedge16 import I, J


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"replyrace-{split}-local.npz")
        edge = np.load(OUT / f"replyedge-{split}-local.npz")["grid"]
        r, e, j, mask, first, y = [data[k] for k in ("r", "e", "j", "mask", "first", "y")]
        prob = {k: data[k].astype(float) for k in ("grid", "static", "reverse")}
        uniform = prob["grid"].copy()
        p = uniform[:, :8].reshape(-1, 2, 4)
        p[:] = p.sum(2, keepdims=True) * mask[:, None] / mask.sum(1)[:, None, None].clip(min=1)
        np.testing.assert_allclose(p.sum(2), prob["grid"][:, :8].reshape(-1, 2, 4).sum(2), atol=1e-7)
        prob["uniform"] = uniform

        def aggregate(v, mass, r=r, j=j):
            result = np.zeros((n, 21))
            for t in (0, 1):
                np.add.at(result, (r[:, None], j + 10 * t), mass[:, None] * v[:, 4 * t : 4 * t + 4])
            result[:, -1] = 1 - result[:, :20].sum(1)
            assert result.min() > -1e-6
            return result

        full = {k: aggregate(v, edge[r, e]) for k, v in prob.items()}
        target = aggregate(y, first)
        assert target[:, :20].sum() == 280
        multi = first & (mask.sum(1) >= 2)

        def collapse(v):
            return np.c_[v[:, :-1].reshape(len(v), 2, -1).sum(1), v[:, -1]]

        for name, f, t, ps in [
            ("prospective", dev, target, full),
            ("pair_known", dev.iloc[r[multi]], y[multi], {k: v[multi] for k, v in prob.items()}),
        ]:
            w = weights(f)
            for task, transform in [("who_when", lambda x: x), ("who", collapse)]:
                obs = transform(t)
                loss = {k: ((transform(v) - obs) ** 2).sum(1) for k, v in ps.items()}
                for k, u in loss.items():
                    if k == "grid":
                        continue
                    v = loss["grid"]
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            task=task,
                            control=k,
                            windows=len(f),
                            trades=int(obs[:, :-1].sum()),
                            reference=w @ u,
                            brier=w @ v,
                            **interval(f, w, u - v),
                        )
                    )
        # Conditional identity ranking on actual trades, excluding single candidates.
        use = multi & ~y[:, -1]
        f = dev.iloc[r[use]]
        w = weights(f)
        obs = collapse(y[use])[:, :4]

        def accuracy(v, use=use, obs=obs):
            q = collapse(v[use])[:, :4]
            best = q == q.max(1, keepdims=True)
            return (best * obs).sum(1) / best.sum(1)

        v = accuracy(prob["grid"])
        for key in ("static", "reverse", "uniform"):
            u = accuracy(prob[key])
            rows.append(
                dict(
                    split=split,
                    scope="trade_known",
                    task="identity_error",
                    control=key,
                    windows=len(f),
                    trades=len(f),
                    reference=1 - w @ u,
                    brier=1 - w @ v,
                    **interval(f, w, v - u),
                )
            )
        for key in ("state", "grid", "reverse"):
            q = np.load(OUT / f"replyedge-{split}-local.npz")[key][:, :50]
            rev = J * 5 + I % 5
            z = q + q[:, rev]
            a, b = r[first], e[first]
            print(
                split,
                key,
                len(a),
                np.mean(q[a, b] == q[a].max(1)),
                np.mean(z[a, b] == z[a].max(1)),
                np.mean(q[a, b] > q[a, rev[b]]),
            )
    frame = pd.DataFrame(rows).rename(columns={"brier": "loss"})
    frame.to_csv(OUT / "replyrace.csv", index=False)


if __name__ == "__main__":
    main()
