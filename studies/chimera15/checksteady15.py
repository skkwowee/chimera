"""Score forecast level and revision together against controls."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from revision15 import windows
from steady15 import MODES, SEEDS
from swing15 import DEST, load_forecasts, weights


def main(transfer, test, space=False, study=None):
    from features14 import development

    dev, _, models = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    prev, groups = windows(dev, h)
    base = models["candidate"]["win"][:, 1]
    y = dev.win.to_numpy()
    prefix = ("steadyspace" if space else "steady") + ("maps" if transfer else "")
    if study is not None:
        label, modes = study
        prefix = label + ("maps" if transfer else "")

        controls = [(k, "moving") for k in modes if k != "moving"]
    elif space:
        from steadyspace15 import MODES as modes

        controls = [(k, "moving") for k in modes if k != "moving"] + [("resources", "static")]
    else:
        modes = MODES
        controls = [(k, v) for k in ("plain", "repeat", "every") for v in ("stable", "quiet")]
    preds = {"candidate": base}
    for name in modes:
        z = np.tile(base, (len(SEEDS), 1)) if test else np.load(DEST / f"{prefix}-{name}.npy")
        assert z.shape == (len(SEEDS), n) and z.min() >= 0 and z.max() <= 1
        preds[name] = z.mean(0)
        preds[name + "25"] = 0.75 * base + 0.25 * preds[name]
    rows = []
    for group, mask in {"all": np.ones(n, bool), **groups}.items():
        frame = dev[mask]
        wt = weights(frame)
        for ctrl, key in [("candidate", k) for k in preds if k != "candidate"] + controls:
            q = preds[key]
            a = (preds[ctrl][mask] - y[mask]) ** 2
            b = (q[mask] - y[mask]) ** 2
            old = q[np.where(prev < 0, np.arange(n), prev)[mask]]
            rows.append(
                dict(
                    group=group,
                    windows=mask.sum(),
                    control=ctrl,
                    recipe=key,
                    reference=wt @ a,
                    brier=wt @ b,
                    energy=wt @ ((q[mask] - old) ** 2),
                    revision=wt @ ((old - y[mask]) ** 2 - b),
                    **interval(frame, wt, a - b),
                )
            )
    table = pd.DataFrame(rows)
    if test:
        np.testing.assert_allclose(table.gain, 0, atol=1e-7)
        print("Checked", len(table))
    else:
        table.to_csv(DEST / f"{prefix}_winner.csv", index=False)
        print(table[(table.control == "plain") | (table.group == "all")].round(6).to_string(index=False))


if __name__ == "__main__":
    main("--maps" in sys.argv, "--test" in sys.argv, "--space" in sys.argv)
