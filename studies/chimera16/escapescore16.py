"""Hold HP-adjusted side and subsequent losses fixed while replacing hazard."""

import numpy as np
import pandas as pd
from hazard16 import GROUP, combine
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights
from routescore16 import forecast
from scipy.special import expit, logit
from soundparts16 import parts


def health(split):
    ref = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
    share = ref[:, GROUP[1]].sum(1) / ref[:, GROUP].sum((1, 2))
    z = np.load(OUT / f"duelaudit-{split}-local.npz")
    own = z["own"][:, 0].sum(1) / z["own"].sum((1, 2))
    hp = expit(logit(share) + logit(own) - logit(z["masked"][:, 10]))
    return combine(ref, ref > 0, (np.c_[share, hp], ref[:, GROUP]), "side")


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    truth = np.eye(8)[sequence()[:n]]
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        base = health(split)
        data = dict(np.load(OUT / f"escape-{split}-local.npz"))
        data["motion"] = np.load(OUT / f"tempo-{split}-local.npz")["motion"]
        q = {k: parts(base, x)["hazard"] for k, x in data.items()}
        q["hp"] = base
        for x in q.values():
            np.testing.assert_allclose(x[:, 7], base[:, 7])
            np.testing.assert_allclose(
                x[:, 1:7] / x[:, 1:7].sum(1, keepdims=True),
                base[:, 1:7] / base[:, 1:7].sum(1, keepdims=True),
                atol=1e-9,
            )
        p, loss = forecast(split, q, np.arange(n), truth)
        for a, b in [
            ("counts", "hp"),
            ("hp", "motion"),
            ("motion", "damage"),
            ("damage", "context"),
            ("context", "common"),
            ("common", "actual"),
            ("older", "actual"),
            ("swap", "actual"),
            ("motion", "actual"),
            ("hp", "actual"),
        ]:
            for task, ref, model, target in [
                ("any_death", 1 - q[a][:, 0], 1 - q[b][:, 0], 1 - truth[:, 0]),
                ("winner", p[a], p[b], y),
                ("sequence", loss[a], loss[b], None),
            ]:
                ece = None
                if target is not None:
                    ece = score(model, target, w)["ece"]
                    ref = (ref - target) ** 2
                    model = (model - target) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=a,
                        model=b,
                        reference=w @ ref,
                        brier=w @ model,
                        ece=ece,
                        **interval(dev, w, ref - model),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "escapescore.csv", index=False)


if __name__ == "__main__":
    main()
