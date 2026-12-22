"""Ulmus. Post hoc combination of objective and player risk updates.

Keep the trained Context and Objective win forecasts fixed. Compute
the change on integrating the ten individual player risks, relative to
Context. Apply half of that change to Objective and compare with each
component. Full strength and the joint count forecast are controls.
No held labels enter predictions, no mixing coefficients fitted.
Clean removes every training demo sharing a player with the held one
and is scored only on live rounds. All panels overlap.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from sumacbuy16 import evaluate
from ulmusscore16 import FILE, laws, read, resolve


def main():
    with np.load(FILE) as f:
        t = dict(f)
    r = t["r"]
    frame = development()[0].iloc[r].reset_index(drop=True)
    open0 = t["alive"][:, :, 2].any(1)
    rows = []
    for s in ("strict", "teams", "maps", "clean"):
        source = "strict" if s == "clean" else s
        pre = "clean_" if s == "clean" else ""
        q = laws(t, read(t, s, "graph"))
        with np.load(OUT / f"ulmusvalue-{source}-local.npz") as f:
            np.testing.assert_array_equal(t["e"], f["e"])
            context = f[pre + "context"]
            objective = f[pre + "objective"]
        np.testing.assert_allclose(context[open0], q["base"][open0], atol=2.0e-6)
        value = (q["independent"] * resolve(s, t)).sum(1)
        delta = (value - context) * open0
        joint = (q["integrated"] - context) * open0
        bank = dict(
            context=context,
            objective=objective,
            full=(objective + delta).clip(0, 1),
            half=(objective + 0.5 * delta).clip(0, 1),
            joint=(objective + 0.5 * joint).clip(0, 1),
            players=context + delta,
        )
        tests = [
            ("objective", "half"),
            ("context", "half"),
            ("players", "half"),
            ("joint", "half"),
            ("objective", "full"),
        ]
        for scope, idx in dict(all=np.arange(len(r)), first=first(r, t["clock"], -np.arange(len(r)))).items():
            if s == "clean":
                idx = idx[open0[idx]]
            evaluate(
                rows,
                s,
                "injury",
                scope,
                frame.iloc[idx].reset_index(drop=True),
                t["won"][idx],
                {k: v[idx] for k, v in bank.items()},
                tests,
                np.ones(len(idx)),
            )
    df = pd.DataFrame(rows)
    print(df[(df.scope == "all") & (df.ref == "context")].to_string(index=False))
    df.to_csv(OUT / "ulmusblend.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
