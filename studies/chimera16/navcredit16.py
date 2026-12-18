"""Who damages a defender whose approach has high marginal sight cost?

Use risknavcheck cutoffs and deduplicate defenders per group. Conditional
credit compares the credited killer or unique first damaging attacker to
other live attackers. Projected samples lie on the unpenalized approach.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    nav = np.load(OUT / "approachray-local.npz")
    risk = np.load(OUT / "risknav-local.npz")
    np.testing.assert_array_equal(nav["ix"], risk["ix"])
    use = nav["ix"] < n
    ix = nav["ix"][use]
    x = h[ix, -1]
    ok = (x[:, 5:, 5] > 0) & nav["trusted"][use]
    live = x[:, :5, 5] > 0
    length = nav["length"][use]
    cost = risk["cost"][use, :, 1]
    view = np.load(OUT / "pastview-local.npz")["possible"][ix, -1, :5, 5:].transpose(0, 2, 1)
    proj = nav["possible"][use, :, :, 0].transpose(0, 2, 1, 3)
    ahead = proj.any(3)
    close = abs(length[:, :, None] - length[:, None, :]) <= 300
    pair = ok[:, :, None] & ok[:, None, :] & ((cost[:, :, None] - cost[:, None, :]) >= 125)
    hidden = ~view.any(2)
    events = np.load(OUT / "outcomes-local.npz")
    dead = events["when"][ix, 5:] > 0
    killer = events["who"][ix, 5:]
    damage = events["damage"][ix, :5, 5:].transpose(0, 2, 1)
    delay = np.where((damage > 0) & live[:, None, :], damage, 999)
    hit = (delay == delay.min(2, keepdims=True)) & (delay <= 320)
    unique = hit & (hit.sum(2, keepdims=True) == 1)
    kill = (killer[..., None] == np.arange(5)) & dead[..., None] & live[:, None, :]
    rows = []
    for name, mask in [
        ("all", pair),
        ("matched", pair & close),
        ("matched_hidden", pair & close & hidden[:, :, None] & hidden[:, None, :]),
    ]:
        for group, valid in [("higher", mask.any(2)), ("lower", mask.any(1))]:
            r, b = np.where(valid)
            for key, v in [
                ("current", view),
                ("projected", ahead),
                ("new", ahead & ~view),
                ("both", ahead & view),
                ("125", proj[..., 0]),
                ("250", proj[..., 1]),
                ("500", proj[..., 2]),
            ]:
                for label, att in [("kill", kill), ("first_hit", unique)]:
                    # New sight credit compares only currently hidden alternatives.
                    candidates = live[r].copy()
                    if key == "new":
                        candidates &= ~view[r, b]
                    z = v[r, b] & candidates
                    credit = att[r, b] & candidates
                    available = candidates.sum(1)
                    count = z.sum(1)
                    mixed = (count > 0) & (count < available)
                    event = credit.any(1)
                    exact = (credit & z).any(1)
                    choice = mixed & event
                    rows.append(
                        dict(
                            sample=name,
                            member=group,
                            coverage=key,
                            outcome=label,
                            pairs=mask.sum(),
                            defenders=len(r),
                            windows=np.unique(r).size,
                            series=dev.series.iloc[ix[r]].nunique(),
                            dead=dead[r, b].sum(),
                            events=event.sum(),
                            covered=(count > 0).sum(),
                            exact=exact.sum(),
                            mixed=mixed.sum(),
                            choices=choice.sum(),
                            choice_exact=exact[choice].sum(),
                            uniform=(count[choice] / available[choice]).sum(),
                            covered_slots=count[mixed].sum(),
                            alternative_slots=(available - count)[mixed].sum(),
                            alternative_credit=(choice & ~exact).sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    assert (out.choices == out.choice_exact + out.alternative_credit).all()
    out.to_csv(OUT / "navcredit.csv", index=False)
    print(
        out[(out.coverage.isin(["current", "projected", "new"])) & (out["sample"] != "all")]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
