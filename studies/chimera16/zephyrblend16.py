"""Does the opening route improvement complement ongoing step pressure?

Use the opening control only at exactly ten seconds. Apply Zephyr's
facing, secondary access and stalled-source terms at all later clocks.
Also compare applying the sum of the two changes at ten seconds,
applying the route rule at fifteen instead, and removing the opening
change entirely. All times use seconds since freeze end. These choices
were made after examining overlapping development panels. All bounds
are conditional paired series intervals. No effects are causal.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from oaknet16 import SPLITS
from shoalscore16 import checks
from yarncheck16 import metrics


def test(d, rows, s, policy):
    with np.load(OUT / f"zephyrflow-{s}-{policy}-local.npz") as f:
        r = f["r"]
        base = f["yarn"]
        gain = f["fan_early_pressure"] @ WIN
        group = f["group_full"] @ WIN
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(f["relay_short"] @ WIN, base @ WIN, atol=1e-7)
        no = f["relay_none"] @ WIN
    with np.load(OUT / "zephyrstart-adjust-local.npz") as f:
        j = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][j], r)
        shift = f["delta"][j]
    flow = base @ LINK
    old = base @ WIN

    def clip(v):
        return v.clip(flow[:, 3], 1 - flow[:, 2])

    opening = frame.seconds.to_numpy() == 10
    later = frame.seconds.to_numpy() == 15
    attack = clip(no + shift)
    both = np.where(opening, attack, gain)
    bank = dict(
        yarn=old,
        fan=gain,
        group=group,
        both=both,
        grouped=np.where(opening, attack, group),
        double=np.where(opening, clip(no + 2 * shift), gain),
        sum=np.where(opening, clip(gain - old + no + shift), gain),
        offset=np.where(later, attack, gain),
        limit=clip(old + (both - old).clip(-0.015, 0.015)),
    )
    scores = {k: metrics(y, v) for k, v in bank.items()}
    for name, mask in dict(all=r >= 0, start=opening, rest=~opening, even=abs(old - 0.5) < 0.1).items():
        pairs = [
            ("yarn", "both"),
            ("fan", "both"),
            ("yarn", "fan"),
            ("yarn", "grouped"),
            ("grouped", "both"),
            ("yarn", "limit"),
        ]
        if name in ("all", "start"):
            pairs.extend(
                [("yarn", "double"), ("fan", "double"), ("both", "double"), ("both", "sum"), ("offset", "both")]
            )
        checks(rows, s, frame, name, scores, pairs, mask, policy)
    np.savez(OUT / f"zephyrblend-{s}-{policy}-local.npz", r=r, **bank)


def main():
    d = development()[0]
    rows = []
    for s in SPLITS:
        for policy in ("review", "clock"):
            test(d, rows, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "zephyrblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
