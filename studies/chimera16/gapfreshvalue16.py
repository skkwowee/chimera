"""Do event-time forecasts of the next kill improve round odds?

Condition on observed opening identity and refreshed roster. Learn T-win
scenarios from only the outer training fold. Marginalize over predicted
follow-ups, including no response, at every opening. Hold the scenario
values fixed when swapping in stale probabilities. Equal opener weights.
The retrospective scenario chosen by the recorded outcome is a diagnostic
only. The first kill is already observed, so these scores do not share
a population or clock with the ordinary replay models.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapfreshwin16 import design
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from gapreplyvalue16 import paths
from history16 import OUT, development, folds, load_forecasts
from scipy.special import expit, logit


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, forms, _, _ = design(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(t["first_tick"] > 0))
    y = d.win.to_numpy()[r]
    # Map the five roles to actual team causing the next kill.
    ct = t["killer"][r] // 5
    role = t["reply"][r]
    side = np.stack([np.zeros_like(ct), 1 + ct, 1 + ct, 2 - ct, 2 - ct], axis=1)
    separate = np.c_[np.zeros_like(ct), np.arange(1, 5) + 4 * ct[:, None]]
    ar = np.arange(len(r))
    records = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        idx = r[test]
        diff = setup(d, idx)
        simple = np.full(len(r), np.nan)
        pooled = simple.copy()
        values = {k: np.full((len(r), 5), np.nan) for k in ("side", "role")}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            assert np.isnan(simple[b]).all()
            simple[b] = paths(forms["fresh"], y, None, 1, a, b)[:, 0]
            pooled[b] = paths(forms["full"], y, None, 1, a, b)[:, 0]
            for key, code, size in [("side", side, 3), ("role", separate, 9)]:
                q = paths(forms["fresh"], y, code[ar, role], size, a, b)
                values[key][b] = np.take_along_axis(q, code[b], axis=1)
        assert np.array_equal(np.isfinite(simple), test)
        check = pd.read_csv(OUT / "gapfreshwin.csv").query("split==@split and scope=='all' and model=='fresh'").iloc[0]
        np.testing.assert_allclose(((simple[test] - y[test]) ** 2).mean(), check.brier, atol=1e-6)
        with np.load(OUT / f"gapfresh-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            reply = {k: z[k] for k in z.files if k != "r"}
        with np.load(OUT / f"gaplive-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            reply["full_prior"] = z["full"]
        reply["revealed"] = np.eye(5)[role[test]]
        pred = {}
        for key, v in values.items():
            pred[key + "_values"] = v[test]
            models = {k: (v[test] * p).sum(1) for k, p in reply.items()}
            models.update(direct=simple[test], pooled=pooled[test])
            # Preserve follow-up frequency, give both sides equal mass.
            # Diagnostic only, regardless of role constraints.
            balanced = reply["walls"].copy()
            both = balanced[:, 1:].reshape(-1, 2, 2).mean(1)
            balanced[:, 1:] = np.tile(both, (1, 2))
            models["neutral"] = (balanced * v[test]).sum(1)
            models["change_only"] = expit(logit(simple[test]) + logit(models["walls"]) - logit(models["history"]))
            loss = {k: (p - y[test]) ** 2 for k, p in models.items()}
            for model, p in models.items():
                pred[key + "_" + model] = p
                for ctrl in ("direct", "history", "neutral", "pooled"):
                    records.append(
                        dict(
                            split=split,
                            scenario=key,
                            model=model,
                            ref=ctrl,
                            n=len(idx),
                            brier=loss[model].mean(),
                            mean_change=abs(p - models[ctrl]).mean(),
                            **diff(loss[ctrl] - loss[model]),
                        )
                    )
        np.savez_compressed(OUT / f"gapfreshvalue-{split}-local.npz", r=idx, **pred)
    out = pd.DataFrame(records)
    out.to_csv(OUT / "gapfreshvalue.csv", index=False)
    print(
        out.query(
            "(model=='walls' and ref in ['direct','history','neutral']) "
            "or (scenario=='side' and model in ['revealed','sight','pooled'] and ref=='direct')"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
