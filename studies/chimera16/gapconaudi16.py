"""Development audit of frozen prospective no-trade probabilities.
Multiclass Brier = 1.5 x binary event squared error + 0.5 x signed
(T minus CT probability) squared error. Signed score includes magnitude.
Conditional direction is scored separately on realized untraded kills.
Future round end is a retrospective sensitivity only, subject to selection.
Fixed-prediction paired intervals resample whole series.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gapconsequence16 import labels
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    stop = round_limits(d)
    live = h[:, -1, :, 5] > 0
    n = len(load_forecasts()[0])
    rows = []
    for split in ["teams", "maps", "extra"]:
        with np.load(OUT / f"gapconsequence-{split}-local.npz") as f:
            r, i, j, q = [f[k] for k in ("r", "i", "j", "quiet")]
            pred = {k: f["net_" + k] for k in ("personal", "counts", "near", "angles", "team")}
        assert ((r >= n) == (split == "extra")).all()
        alive = live[r].reshape(-1, 2, 5).sum(2)
        multi = alive.min(1) >= 2
        full = stop[r] >= 320
        y, trade, lead = labels(r, i, j, live)
        assert (lead[y > 0] <= stop[r][y > 0]).all()
        target = np.where(trade, 0, y)
        hit = target > 0
        truth = np.eye(3)[target]
        losses = {}
        for k, p in pred.items():
            event = 1 - p[:, 0]
            signed = p[:, 1] - p[:, 2]
            a = 1.5 * (event - hit) ** 2
            s = 0.5 * (signed - (truth[:, 1] - truth[:, 2])) ** 2
            joint = ((truth - p) ** 2).sum(1)
            np.testing.assert_allclose(joint, a + s, atol=1e-10)
            side = p[:, 1] / event
            losses[k] = dict(joint=joint, event_component=a, signed_component=s, side=(side - truth[:, 1]) ** 2)
        groups = pd.factorize(d.series.iloc[r])[0]
        m = groups.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        for scope, mask in dict(all=r >= 0, quiet=q).items():
            for cohort, sub in dict(
                all=r >= 0,
                lone=~multi,
                multi=multi,
                short=~full,
                full=full,
                multi_full=multi & full,
                multi_short=multi & ~full,
                even=multi & (alive[:, 0] == alive[:, 1]),
            ).items():
                eligible = mask & sub
                for task in losses["near"]:
                    ok = eligible & hit if task == "side" else eligible
                    if not ok.any():
                        continue
                    g = groups[ok]
                    mass = w @ np.bincount(g, minlength=m)
                    for model, ref in [
                        ("near", "personal"),
                        ("counts", "personal"),
                        ("near", "counts"),
                        ("angles", "near"),
                        ("team", "near"),
                    ]:
                        loss = losses[model][task][ok]
                        delta = losses[ref][task][ok] - loss
                        by = np.bincount(g, delta, minlength=m)
                        lo, hi = np.quantile((w @ by)[mass > 0] / mass[mass > 0], [0.025, 0.975])
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                cohort=cohort,
                                task=task,
                                model=model,
                                ref=ref,
                                n=len(g),
                                hits=hit[ok].sum(),
                                trades=trade[eligible].sum(),
                                series=np.unique(g).size,
                                loss=loss.mean(),
                                gain=delta.mean(),
                                low=lo,
                                high=hi,
                                improved=(by > 0).sum(),
                                contribution=delta.sum() / (mask & hit if task == "side" else mask).sum(),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconaudi.csv", index=False)
    print(
        out.query(
            "split!='maps' and scope=='quiet' and model=='near' and ref=='personal' "
            "and cohort in ('all','multi','multi_full','lone')"
        )
        .round(6)
        .to_string(index=False)
    )
    print(
        out.query("scope=='quiet' and cohort in ('all','multi_full') and task=='joint'").round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
