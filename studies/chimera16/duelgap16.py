"""Do side forecasts add signal to the incumbent, and where do they fail?"""

import numpy as np
import pandas as pd
from duelscore16 import evaluate
from hazard16 import GROUP, combine
from history16 import OUT, load_forecasts
from order16 import sequence, weights
from routescore16 import forecast
from scipy.special import expit, logit


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    seq = sequence()
    resolved = (seq[:n] > 0) & (seq[:n] < 7)
    truth = np.eye(8)[seq[:n]]
    rows = []
    audit = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        event = ref[:, GROUP].sum((1, 2))
        share = ref[:, GROUP[1]].sum(1) / event
        data = dict(np.load(OUT / f"duelside-{split}-local.npz"))
        data.update(dict(np.load(OUT / f"duelhealth-{split}-local.npz")))
        probs = {k: q[:, 0].sum(1) / q.sum((1, 2)) for k, q in data.items()}
        pairs = []
        for key in ("meanhp", "shifthp", "nohp", "geometry", "peer", "direction"):
            pairs.append((key, "own"))
            name = "delta_" + key
            probs[name] = expit(logit(share) + logit(probs["own"]) - logit(probs[key]))
            pairs.append(("counts", name))
        rows.extend(evaluate(split, dev, probs, seq, pairs))
        q = {
            k: combine(ref, ref > 0, (np.c_[event, probs[k]], ref[:, GROUP]), "side")
            for k in ("own", "delta_meanhp", "delta_peer", "delta_direction")
        }
        p, _ = forecast(split, q, np.arange(n), truth)
        for key in q:
            if key == "counts":
                continue
            change = p[key] - p["counts"]
            linear = 2 * (y - p["counts"]) * change
            penalty = change**2
            for group, flag in [
                ("all", event >= 0),
                ("resolved", resolved),
                ("none", seq[:n] == 0),
                ("ties", seq[:n] == 7),
                ("likely", event >= 0.5),
                ("unlikely", event < 0.5),
            ]:
                audit.append(
                    dict(
                        split=split,
                        model=key,
                        group=group,
                        windows=flag.sum(),
                        mass=w @ flag,
                        mean_abs_shift=w[flag] @ abs(change[flag]) / w[flag].sum(),
                        alignment=w[flag] @ linear[flag],
                        penalty=w[flag] @ penalty[flag],
                        contribution=w[flag] @ (linear[flag] - penalty[flag]),
                    )
                )
            np.testing.assert_allclose(w @ (linear - penalty), w @ ((p["counts"] - y) ** 2 - (p[key] - y) ** 2))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "duelgap.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "duelgapbins.csv", index=False)
    print(
        frame[
            (frame.task == "winner") | (frame.control.isin(["meanhp", "shifthp", "nohp"]) & (frame.task == "direction"))
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
